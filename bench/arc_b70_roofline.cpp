// Standalone Intel Arc Pro B70 (Xe2-HPG / BMG-G31) SYCL roofline & quantized kernel benchmark.
//
// Compile directly (Windows Intel oneAPI DPC++ 2026.1+, no CMake required):
//   Note: When using VS 2022 Build Tools (not full IDE), set VS2022INSTALLDIR first:
//     set "VS2022INSTALLDIR=C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools"
//     call "C:\Program Files (x86)\Intel\oneAPI\setvars.bat" intel64
//   icx /EHsc -fsycl -fsycl-targets=intel_gpu_bmg_g31 -O3 ^
//       -Xs "-options -cl-intel-greater-than-4GB-buffer-required" ^
//       bench/arc_b70_roofline.cpp -o arc_b70_roofline.exe
//
// Compile directly (Linux Intel oneAPI DPC++ 2026.1+):
//   icpx -fsycl -fsycl-targets=intel_gpu_bmg_g31 -O3 \
//        -Xs "-options -cl-intel-greater-than-4GB-buffer-required" \
//        bench/arc_b70_roofline.cpp -ldl -o arc_b70_roofline
//
// Sections:
//   1. Device & hardware probe (SYCL device info, SLM, SG sizes, matrix_combinations,
//      Level Zero immediate command list status, runtime-loaded ze_loader Sysman & DXGI VRAM).
//   2. Cold GDDR6 streaming read bandwidth (>= 256 MiB, coalesced uint4 loads, % of 608 GB/s).
//   3. Register-resident XMX peak throughput sweeps:
//      (3a) SYCL joint_matrix BF16->FP32 (8x16x16, SG16, 183.5 TF/s nominal),
//      (3b) SYCL joint_matrix INT8->INT32 (8x16x32, SG16, 367.0 TOPS nominal),
//      (3c) Intel ESIMD xmx::dpas native integer probe (s8xs8, mixed s4xs8 W4A8, s4xs4 W4A4).
//   4. Muse Glimmer NVFP4_MUL (BlockScaleK16M128x4) + BF16 lm_head kernel race across
//      T in {1, 4, 8, 16, 64, 256}, verified against an independent FP64 host oracle
//      (rel L2 < 0.006) and col-0 bit-invariance check across T.
//   5. Muse Glimmer Xe2-native integer formats benchmark (Q4_G64_FP16, U4Z8_G16_FP16,
//      Q8_G32_FP16) across qkvg/gate_up/down/lm_head: decode GEMV (T in {1,4,8}) + prefill /
//      DFlash2 verify GEMM (T in {8,16,64,256}, W4A16 BF16-XMX vs W4A8/W8A8 INT8-XMX & native
//      ESIMD s4xs8 / s8xs8), verified against FP64 host oracle & col-0 invariance.

#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#if defined(_WIN32)
#    ifndef WIN32_LEAN_AND_MEAN
#        define WIN32_LEAN_AND_MEAN
#    endif
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    include <windows.h>
#    include <dxgi1_4.h>
#else
#    include <dlfcn.h>
#endif

namespace {

using bf16 = sycl::ext::oneapi::bfloat16;
namespace sycl_matrix = sycl::ext::oneapi::experimental::matrix;
namespace esimd       = sycl::ext::intel::esimd;
namespace esimd_xmx   = sycl::ext::intel::esimd::xmx;
namespace esimd_lsc   = sycl::ext::intel::experimental::esimd;

static_assert(sizeof(bf16) == sizeof(std::uint16_t), "sycl::ext::oneapi::bfloat16 must be 16-bit");
static_assert(sizeof(sycl::uint2) == 8 && alignof(sycl::uint2) == 8, "sycl::uint2 must be 8B aligned");
static_assert(sizeof(sycl::uint4) == 16 && alignof(sycl::uint4) == 16, "sycl::uint4 must be 16B aligned");

constexpr double kNominalMemoryGbs   = 608.0; // Arc Pro B70: 256-bit GDDR6 @ 19 Gbps
constexpr double kOracleRelL2Limit   = 0.006; // Matches tests/ops/test_muse_projections.cpp (A16)
constexpr double kOracleRelL2LimitA8 = 0.015; // Dynamic symmetric INT8 activation bound (A8)
constexpr int kSubGroupSize          = 16;

// ---------------------------------------------------------------------------
// CLI Options
// ---------------------------------------------------------------------------

struct Options {
    std::string only     = "all"; // all | probe | bw | xmx | nvfp4 | bf16 | int
    std::size_t bw_mib   = 512;   // Must be >= 256 MiB for cold GDDR6 traffic
    int warmup           = 6;
    int iters            = 20;
    int device_index     = -1;    // -1 = auto-select Intel Level Zero GPU
    bool verify_oracle   = true;
};

void print_help(const char* argv0) {
    std::printf(
        "Usage: %s [options]\n"
        "  --only <all|probe|bw|xmx|nvfp4|bf16|int>  section to run (default: all)\n"
        "  --bw-mib <N>                              GDDR6 read buffer MiB, >= 256 (default: 512)\n"
        "  --warmup <N>                              warmup iterations (default: 6)\n"
        "  --iters <N>                               timed iterations (default: 20)\n"
        "  --device <idx>                            SYCL GPU index override (default: auto)\n"
        "  --skip-oracle                             skip FP64 host oracle & col-0 checks\n"
        "  --help                                    show this message\n",
        argv0);
}

int parse_int_arg(const char* val, const char* flag, int min_val) {
    char* end   = nullptr;
    long parsed = std::strtol(val, &end, 10);
    if (end == val || *end != '\0' || parsed < min_val ||
        parsed > std::numeric_limits<int>::max()) {
        std::fprintf(stderr, "Invalid integer for %s: %s\n", flag, val);
        std::exit(EXIT_FAILURE);
    }
    return static_cast<int>(parsed);
}

Options parse_options(int argc, char** argv) {
    Options opt;
    for (int i = 1; i < argc; ++i) {
        const char* arg = argv[i];
        if (std::strcmp(arg, "--help") == 0 || std::strcmp(arg, "-h") == 0) {
            print_help(argv[0]);
            std::exit(EXIT_SUCCESS);
        } else if (std::strcmp(arg, "--skip-oracle") == 0) {
            opt.verify_oracle = false;
        } else if (std::strcmp(arg, "--only") == 0 && i + 1 < argc) {
            opt.only = argv[++i];
        } else if (std::strcmp(arg, "--bw-mib") == 0 && i + 1 < argc) {
            opt.bw_mib = static_cast<std::size_t>(parse_int_arg(argv[++i], arg, 256));
        } else if (std::strcmp(arg, "--warmup") == 0 && i + 1 < argc) {
            opt.warmup = parse_int_arg(argv[++i], arg, 0);
        } else if (std::strcmp(arg, "--iters") == 0 && i + 1 < argc) {
            opt.iters = parse_int_arg(argv[++i], arg, 1);
        } else if (std::strcmp(arg, "--device") == 0 && i + 1 < argc) {
            opt.device_index = parse_int_arg(argv[++i], arg, 0);
        } else {
            std::fprintf(stderr, "Unknown or incomplete option: %s\n", arg);
            print_help(argv[0]);
            std::exit(EXIT_FAILURE);
        }
    }
    return opt;
}

bool section_enabled(const Options& opt, const char* name) {
    return opt.only == "all" || opt.only == name;
}

// ---------------------------------------------------------------------------
// Numerics, Codecs & BlockScaleK16M128x4 Layout (Host + Device)
// ---------------------------------------------------------------------------

inline std::uint32_t bit_cast_u32(float f) noexcept {
    return sycl::bit_cast<std::uint32_t>(f);
}

inline float bit_cast_f32(std::uint32_t u) noexcept {
    return sycl::bit_cast<float>(u);
}

inline bf16 bf16_from_bits(std::uint16_t bits) noexcept {
    return sycl::bit_cast<bf16>(bits);
}

inline std::uint16_t bf16_to_bits(bf16 v) noexcept {
    return sycl::bit_cast<std::uint16_t>(v);
}

// Exact IEEE-754 Round-to-Nearest-Even FP32 -> BF16 bits (matching test_muse_projections.cpp).
inline std::uint16_t f32_to_bf16_bits(float f) noexcept {
    const std::uint32_t u = bit_cast_u32(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) {
        return static_cast<std::uint16_t>((u >> 16) | 0x0040u);
    }
    return static_cast<std::uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

inline float bf16_bits_to_f32(std::uint16_t w) noexcept {
    return bit_cast_f32(static_cast<std::uint32_t>(w) << 16);
}

// Branchless zero-LUT E2M1 decode -> FP32 (exact for all 16 4-bit codes).
inline float decode_e2m1_f32(std::uint32_t nib) noexcept {
    const std::uint32_t mag  = nib & 7u;
    const std::uint32_t bits = ((nib & 8u) << 28) |
                               (mag >= 2u ? ((mag + 252u) << 22) : (mag * 0x3f000000u));
    return bit_cast_f32(bits);
}

// Branchless zero-LUT E4M3FN decode -> FP32 (exact for all finite codes including subnormals).
inline float decode_e4m3fn_f32(std::uint8_t s) noexcept {
    const std::uint32_t sign  = (static_cast<std::uint32_t>(s) & 0x80u) << 24;
    const std::uint32_t abs_s = static_cast<std::uint32_t>(s) & 0x7fu;
    const std::uint32_t mag_bits =
        abs_s >= 8u ? ((abs_s << 20) + 0x3c000000u)
                    : bit_cast_u32(static_cast<float>(abs_s) * 0x1p-9f);
    return bit_cast_f32(sign | mag_bits);
}

// Branchless exact FP32 -> BF16x2 pack for finite E2M1 * E4M3FN products (guaranteed <= 6
// significand bits, so truncation >> 16 is bit-identical to IEEE RNE with zero branches).
inline std::uint32_t pack_exact_bf16x2(float v0, float v1) noexcept {
    return (bit_cast_u32(v0) >> 16) | (bit_cast_u32(v1) & 0xffff0000u);
}

// Byte offset within the BlockScaleK16M128x4 scale plane (matches src/ops/common/quant/nvfp4.h).
inline std::int64_t nvfp4_scale_byte_offset(int row, int group, int k) noexcept {
    return static_cast<std::int64_t>((row / 128) * (k / 64) + (group / 4)) * 512 +
           (row & 31) * 16 + ((row & 127) >> 5) * 4 + (group & 3);
}

// Independent FP64 host oracle decoders (matches tests/ops/quantized_weight.h).
inline double decode_e2m1_fp64(std::uint8_t word) noexcept {
    constexpr double kMag[8] = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};
    const double mag         = kMag[word & 0x07u];
    return (word & 0x08u) == 0 ? mag : -mag;
}

inline double decode_e4m3fn_fp64(std::uint8_t word) {
    const bool negative   = (word & 0x80u) != 0;
    const std::uint32_t e = (word >> 3) & 0x0fu;
    const std::uint32_t m = word & 0x07u;
    double mag            = 0.0;
    if (e == 0) {
        mag = (m == 0) ? 0.0 : static_cast<double>(m) * 0x1p-9;
    } else {
        if (e == 0x0fu && m == 0x07u) {
            throw std::invalid_argument("E4M3FN NaN scale encountered in oracle");
        }
        constexpr double kPow[16] = {0.0,   0x1p-6, 0x1p-5, 0x1p-4, 0x1p-3, 0x1p-2, 0x1p-1, 1.0,
                                     2.0,   4.0,    8.0,    16.0,   32.0,   64.0,   128.0,  256.0};
        mag = (1.0 + static_cast<double>(m) / 8.0) * kPow[e];
    }
    return negative ? -mag : mag;
}

void verify_codecs_self_test() {
    for (std::uint32_t c = 0; c < 16; ++c) {
        const double fast = static_cast<double>(decode_e2m1_f32(c));
        const double ref  = decode_e2m1_fp64(static_cast<std::uint8_t>(c));
        if (fast != ref) {
            throw std::runtime_error("E2M1 branchless decoder mismatch");
        }
    }
    for (std::uint32_t s = 0; s < 256; ++s) {
        if ((s & 0x7fu) == 0x7fu) continue; // E4M3FN NaN
        const double fast = static_cast<double>(decode_e4m3fn_f32(static_cast<std::uint8_t>(s)));
        const double ref  = decode_e4m3fn_fp64(static_cast<std::uint8_t>(s));
        if (fast != ref) {
            throw std::runtime_error("E4M3FN branchless decoder mismatch");
        }
    }
    // Verify exactness of BF16(E2M1 * nonnegative finite E4M3FN) before matrix_scale.
    for (std::uint32_t s = 0; s < 127; ++s) {
        const float sf  = decode_e4m3fn_f32(static_cast<std::uint8_t>(s));
        const double sd = decode_e4m3fn_fp64(static_cast<std::uint8_t>(s));
        for (std::uint32_t c = 0; c < 16; ++c) {
            const float prod   = decode_e2m1_f32(c) * sf;
            const bf16 as_bf16 = bf16_from_bits(f32_to_bf16_bits(prod));
            const std::uint16_t fast_bits =
                static_cast<std::uint16_t>(pack_exact_bf16x2(prod, prod) & 0xffffu);
            if (fast_bits != bf16_to_bits(as_bf16)) {
                throw std::runtime_error("pack_exact_bf16x2 mismatch vs f32_to_bf16_bits");
            }
            const double back  = static_cast<double>(bf16_bits_to_f32(bf16_to_bits(as_bf16)));
            const double exact = decode_e2m1_fp64(static_cast<std::uint8_t>(c)) * sd;
            if (back != exact) {
                throw std::runtime_error("E2M1 * E4M3FN -> BF16 exactness invariant violated");
            }
        }
    }

    // Verify exact signed 4-bit extraction and U4Z8 (u - 8 == sext4(u ^ 8)) identity.
    for (int u = 0; u < 16; ++u) {
        const std::uint32_t wu = static_cast<std::uint32_t>(u);
        const int signed_q4    = static_cast<int>(static_cast<std::int32_t>(wu << 28) >> 28);
        const int expected_q4  = (u < 8) ? u : (u - 16);
        if (signed_q4 != expected_q4) {
            throw std::runtime_error("Q4 signed nibble extraction self-test failed");
        }
        const int u4z8_xor =
            static_cast<int>(static_cast<std::int32_t>((wu ^ 8u) << 28) >> 28);
        if (u4z8_xor != (u - 8)) {
            throw std::runtime_error("U4Z8 XOR-8 identity self-test failed");
        }
    }

    // Verify IEEE-754 binary16 decoder on zero, subnormals, and normal values vs sycl::half.
    for (std::uint32_t bits = 0; bits <= 0x7bffu; bits += 7u) {
        const auto h = sycl::bit_cast<sycl::half>(static_cast<std::uint16_t>(bits));
        const double ref = static_cast<double>(static_cast<float>(h));
        const std::uint32_t exp  = (bits >> 10) & 0x1fu;
        const std::uint32_t frac = bits & 0x3ffu;
        const double obs = (exp == 0u)
                               ? std::ldexp(static_cast<double>(frac), -24)
                               : std::ldexp(static_cast<double>(1024u + frac),
                                            static_cast<int>(exp) - 25);
        if (obs != ref) {
            throw std::runtime_error("IEEE-754 FP16 host oracle self-test failed");
        }
    }
}

inline double decode_fp16_fp64(std::uint16_t bits) noexcept {
    const double sign        = (bits & 0x8000u) ? -1.0 : 1.0;
    const std::uint32_t exp  = (bits >> 10) & 0x1fu;
    const std::uint32_t frac = bits & 0x3ffu;
    if (exp == 0u) return sign * std::ldexp(static_cast<double>(frac), -24);
    if (exp == 31u) return (frac == 0u) ? (sign * std::numeric_limits<double>::infinity())
                                        : std::numeric_limits<double>::quiet_NaN();
    return sign * std::ldexp(static_cast<double>(1024u + frac), static_cast<int>(exp) - 25);
}

inline std::uint16_t f32_to_fp16_bits(float f) noexcept {
    return sycl::bit_cast<std::uint16_t>(static_cast<sycl::half>(f));
}

// Deterministic hash generators matching tests/ops/quantized_weight.h.
inline std::uint64_t mix64(std::uint64_t value) noexcept {
    value += 0x9e3779b97f4a7c15ULL;
    value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
    value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
    return value ^ (value >> 31);
}

inline std::uint64_t coordinate(std::uint32_t seed, int row, int col) noexcept {
    return mix64((static_cast<std::uint64_t>(static_cast<std::uint32_t>(row)) << 32) ^
                 static_cast<std::uint32_t>(col) ^
                 (static_cast<std::uint64_t>(seed) * 0x632be59bd9b4e019ULL));
}

inline std::uint8_t native_scale_word(std::uint32_t seed, int row, int group) noexcept {
    // Period 389 sparse exceptions match checkpoint scale distribution (incl. 0 & subnormal 4).
    if (coordinate(seed ^ 0x5c5fu, row, group) % 389u == 0u) {
        constexpr std::uint8_t kExc[4] = {0, 4, 8, 80};
        return kExc[coordinate(seed ^ 0xe4ceu, row, group) & 3u];
    }
    const std::uint8_t base =
        static_cast<std::uint8_t>(28u + (coordinate(seed ^ 0x251ca1u, row, 0) % 8u));
    return static_cast<std::uint8_t>(base + (coordinate(seed ^ 0xb10cu, row, group) & 15u));
}

struct Nvfp4HostFixture {
    int n                      = 0;
    int k                      = 0;
    float weight_scale         = 0.003713f; // Matches test_muse_projections.cpp
    std::vector<std::uint8_t> codes;        // [N, K/2] row-major
    std::vector<std::uint8_t> scales;       // BlockScaleK16M128x4, N * (K/16) bytes

    double logical_weight_fp64(int row, int col) const {
        const std::size_t byte_idx = static_cast<std::size_t>(row) * static_cast<std::size_t>(k / 2) +
                                     static_cast<std::size_t>(col / 2);
        const std::uint8_t packed  = codes[byte_idx];
        const std::uint8_t code    = static_cast<std::uint8_t>((packed >> ((col & 1) * 4)) & 0x0fu);
        const std::uint8_t scale   = scales[static_cast<std::size_t>(
            nvfp4_scale_byte_offset(row, col / 16, k))];
        return decode_e2m1_fp64(code) * decode_e4m3fn_fp64(scale) * static_cast<double>(weight_scale);
    }
};

Nvfp4HostFixture make_nvfp4_fixture(int n, int k, std::uint32_t seed) {
    if ((n % 128) != 0 || (k % 256) != 0) {
        throw std::invalid_argument("NVFP4 fixture requires N % 128 == 0 and K % 256 == 0");
    }
    Nvfp4HostFixture f;
    f.n = n;
    f.k = k;
    f.codes.resize(static_cast<std::size_t>(n) * static_cast<std::size_t>(k / 2));
    f.scales.resize(static_cast<std::size_t>(n) * static_cast<std::size_t>(k / 16));

    const int groups = k / 16;
    for (int r = 0; r < n; ++r) {
        const std::size_t row_base = static_cast<std::size_t>(r) * static_cast<std::size_t>(k / 2);
        for (int c = 0; c < k; c += 2) {
            const std::uint8_t lo = static_cast<std::uint8_t>(coordinate(seed, r, c) & 15u);
            const std::uint8_t hi = static_cast<std::uint8_t>(coordinate(seed, r, c + 1) & 15u);
            f.codes[row_base + static_cast<std::size_t>(c / 2)] =
                static_cast<std::uint8_t>(lo | (hi << 4));
        }
        for (int g = 0; g < groups; ++g) {
            f.scales[static_cast<std::size_t>(nvfp4_scale_byte_offset(r, g, k))] =
                native_scale_word(seed, r, g);
        }
    }
    return f;
}

struct Bf16HostFixture {
    int n = 0;
    int k = 0;
    std::vector<std::uint16_t> weights; // [N, K] row-major BF16 bits

    double logical_weight_fp64(int row, int col) const {
        const std::size_t idx =
            static_cast<std::size_t>(row) * static_cast<std::size_t>(k) + static_cast<std::size_t>(col);
        return static_cast<double>(bf16_bits_to_f32(weights[idx]));
    }
};

Bf16HostFixture make_bf16_fixture(int n, int k, std::uint32_t seed) {
    if ((n % 64) != 0 || (k % 128) != 0) {
        throw std::invalid_argument("BF16 fixture requires N % 64 == 0 and K % 128 == 0");
    }
    Bf16HostFixture f;
    f.n = n;
    f.k = k;
    f.weights.resize(static_cast<std::size_t>(n) * static_cast<std::size_t>(k));
    // Fast deterministic BF16 weights in roughly [-0.08, 0.08] matching realistic lm_head scale.
    constexpr float kScale = 0.08f / 32768.0f;
    for (int r = 0; r < n; ++r) {
        std::uint64_t state = mix64((static_cast<std::uint64_t>(static_cast<std::uint32_t>(r)) << 32) ^
                                    (static_cast<std::uint64_t>(seed) * 0x9e3779b97f4a7c15ULL));
        const std::size_t row_off = static_cast<std::size_t>(r) * static_cast<std::size_t>(k);
        for (int c = 0; c < k; ++c) {
            // SplitMix64 step (fast, full-period, deterministic per row).
            state += 0x9e3779b97f4a7c15ULL;
            std::uint64_t z = (state ^ (state >> 30)) * 0xbf58476d1ce4e5b9ULL;
            z               = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
            z ^= (z >> 31);
            const std::int16_t s16 = static_cast<std::int16_t>(z & 0xffffu);
            f.weights[row_off + static_cast<std::size_t>(c)] =
                f32_to_bf16_bits(static_cast<float>(s16) * kScale);
        }
    }
    return f;
}

// --- Xe2-Native Integer Format Host Fixtures (Exact NInfer Layouts) ---
// Q4_G64_FP16 (RowSplit): [N, K/2] low-nibble=even/high-nibble=odd signed 4-bit [-8..7],
//                         [N, K/64] FP16 positive scales (0.53125 B/param).
struct Q4G64HostFixture {
    int n = 0;
    int k = 0;
    std::vector<std::uint8_t> codes;   // [N, K/2]
    std::vector<std::uint16_t> scales; // [N, K/64] IEEE-754 FP16 bits

    double logical_weight_fp64(int row, int col) const {
        const std::uint8_t byte = codes[static_cast<std::size_t>(row) *
                                            static_cast<std::size_t>(k / 2) +
                                        static_cast<std::size_t>(col >> 1)];
        const std::uint32_t nib = (col & 1) ? static_cast<std::uint32_t>(byte >> 4)
                                            : static_cast<std::uint32_t>(byte & 0x0fu);
        const int q = static_cast<int>(static_cast<std::int32_t>(nib << 28) >> 28);
        const std::uint16_t sc_bits =
            scales[static_cast<std::size_t>(row) * static_cast<std::size_t>(k / 64) +
                   static_cast<std::size_t>(col >> 6)];
        return static_cast<double>(q) * decode_fp16_fp64(sc_bits);
    }
};

Q4G64HostFixture make_q4_g64_fixture(int n, int k, std::uint32_t seed) {
    if ((n % 128) != 0 || (k % 512) != 0) {
        throw std::invalid_argument("Q4_G64 fixture requires N % 128 == 0 and K % 512 == 0");
    }
    Q4G64HostFixture f;
    f.n = n;
    f.k = k;
    const int groups = k / 64;
    f.codes.resize(static_cast<std::size_t>(n) * static_cast<std::size_t>(k / 2));
    f.scales.resize(static_cast<std::size_t>(n) * static_cast<std::size_t>(groups));
    for (int r = 0; r < n; ++r) {
        std::uint64_t state = mix64((static_cast<std::uint64_t>(static_cast<std::uint32_t>(r)) << 32) ^
                                    (static_cast<std::uint64_t>(seed) * 0x9e3779b97f4a7c15ULL));
        auto* code_row      = f.codes.data() + static_cast<std::size_t>(r) * static_cast<std::size_t>(k / 2);
        auto* scale_row     = f.scales.data() + static_cast<std::size_t>(r) * static_cast<std::size_t>(groups);
        for (int g = 0; g < groups; ++g) {
            state += 0x9e3779b97f4a7c15ULL;
            std::uint64_t z = (state ^ (state >> 30)) * 0xbf58476d1ce4e5b9ULL;
            z               = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
            z ^= (z >> 31);
            // Include sparse zero-scale groups matching row_split.py contract (scale=0 => codes=0).
            if (((r * 13 + g) % 389) == 0) {
                scale_row[g] = 0x0000u;
                std::memset(code_row + static_cast<std::size_t>(g * 32), 0, 32);
                continue;
            }
            const float sc = 0.004f + static_cast<float>(z & 0x3ffu) * (0.024f / 1023.0f);
            scale_row[g]   = f32_to_fp16_bits(sc);
            auto* dst_u64  = reinterpret_cast<std::uint64_t*>(code_row + static_cast<std::size_t>(g * 32));
            for (int w = 0; w < 4; ++w) {
                state += 0x9e3779b97f4a7c15ULL;
                std::uint64_t q = (state ^ (state >> 30)) * 0xbf58476d1ce4e5b9ULL;
                q               = (q ^ (q >> 27)) * 0x94d049bb133111ebULL;
                dst_u64[w]      = q ^ (q >> 31);
            }
        }
    }
    return f;
}

// U4Z8_G16_FP16 (PackedU4G16): [N, K/2] unsigned 4-bit u in [0..15] (q = u - 8),
//                              [N, K/16] FP16 positive scales (0.625 B/param).
struct U4Z8G16HostFixture {
    int n = 0;
    int k = 0;
    std::vector<std::uint8_t> codes;   // [N, K/2]
    std::vector<std::uint16_t> scales; // [N, K/16] IEEE-754 FP16 bits

    double logical_weight_fp64(int row, int col) const {
        const std::uint8_t byte = codes[static_cast<std::size_t>(row) *
                                            static_cast<std::size_t>(k / 2) +
                                        static_cast<std::size_t>(col >> 1)];
        const int u = (col & 1) ? static_cast<int>(byte >> 4) : static_cast<int>(byte & 0x0fu);
        const std::uint16_t sc_bits =
            scales[static_cast<std::size_t>(row) * static_cast<std::size_t>(k / 16) +
                   static_cast<std::size_t>(col >> 4)];
        return static_cast<double>(u - 8) * decode_fp16_fp64(sc_bits);
    }
};

U4Z8G16HostFixture make_u4z8_g16_fixture(int n, int k, std::uint32_t seed) {
    if ((n % 128) != 0 || (k % 512) != 0) {
        throw std::invalid_argument("U4Z8_G16 fixture requires N % 128 == 0 and K % 512 == 0");
    }
    U4Z8G16HostFixture f;
    f.n = n;
    f.k = k;
    const int groups = k / 16;
    f.codes.resize(static_cast<std::size_t>(n) * static_cast<std::size_t>(k / 2));
    f.scales.resize(static_cast<std::size_t>(n) * static_cast<std::size_t>(groups));
    for (int r = 0; r < n; ++r) {
        std::uint64_t state = mix64((static_cast<std::uint64_t>(static_cast<std::uint32_t>(r)) << 32) ^
                                    (static_cast<std::uint64_t>(seed) * 0x9e3779b97f4a7c15ULL));
        auto* code_row      = f.codes.data() + static_cast<std::size_t>(r) * static_cast<std::size_t>(k / 2);
        auto* scale_row     = f.scales.data() + static_cast<std::size_t>(r) * static_cast<std::size_t>(groups);
        for (int g = 0; g < groups; ++g) {
            state += 0x9e3779b97f4a7c15ULL;
            std::uint64_t z = (state ^ (state >> 30)) * 0xbf58476d1ce4e5b9ULL;
            z               = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
            z ^= (z >> 31);
            // Match packed_u4.py contract: zero scale admits only zero-point code 8 (0x88 bytes).
            if (((r * 17 + g) % 389) == 0) {
                scale_row[g] = 0x0000u;
                std::memset(code_row + static_cast<std::size_t>(g * 8), 0x88, 8);
                continue;
            }
            const float sc = 0.005f + static_cast<float>(z & 0x3ffu) * (0.020f / 1023.0f);
            scale_row[g]   = f32_to_fp16_bits(sc);
            state += 0x9e3779b97f4a7c15ULL;
            std::uint64_t q = (state ^ (state >> 30)) * 0xbf58476d1ce4e5b9ULL;
            q               = (q ^ (q >> 27)) * 0x94d049bb133111ebULL;
            *reinterpret_cast<std::uint64_t*>(code_row + static_cast<std::size_t>(g * 8)) =
                q ^ (q >> 31);
        }
    }
    return f;
}

// Q8_G32_FP16 (RowSplit): [N, K] signed int8 [-128..127],
//                         [N, K/32] FP16 positive scales (1.0625 B/param).
struct Q8G32HostFixture {
    int n = 0;
    int k = 0;
    std::vector<std::int8_t> codes;    // [N, K]
    std::vector<std::uint16_t> scales; // [N, K/32] IEEE-754 FP16 bits

    double logical_weight_fp64(int row, int col) const {
        const std::int8_t q = codes[static_cast<std::size_t>(row) * static_cast<std::size_t>(k) +
                                    static_cast<std::size_t>(col)];
        const std::uint16_t sc_bits =
            scales[static_cast<std::size_t>(row) * static_cast<std::size_t>(k / 32) +
                   static_cast<std::size_t>(col >> 5)];
        return static_cast<double>(q) * decode_fp16_fp64(sc_bits);
    }
};

Q8G32HostFixture make_q8_g32_fixture(int n, int k, std::uint32_t seed) {
    if ((n % 128) != 0 || (k % 512) != 0) {
        throw std::invalid_argument("Q8_G32 fixture requires N % 128 == 0 and K % 512 == 0");
    }
    Q8G32HostFixture f;
    f.n = n;
    f.k = k;
    const int groups = k / 32;
    f.codes.resize(static_cast<std::size_t>(n) * static_cast<std::size_t>(k));
    f.scales.resize(static_cast<std::size_t>(n) * static_cast<std::size_t>(groups));
    for (int r = 0; r < n; ++r) {
        std::uint64_t state = mix64((static_cast<std::uint64_t>(static_cast<std::uint32_t>(r)) << 32) ^
                                    (static_cast<std::uint64_t>(seed) * 0x9e3779b97f4a7c15ULL));
        auto* code_row      = f.codes.data() + static_cast<std::size_t>(r) * static_cast<std::size_t>(k);
        auto* scale_row     = f.scales.data() + static_cast<std::size_t>(r) * static_cast<std::size_t>(groups);
        for (int g = 0; g < groups; ++g) {
            state += 0x9e3779b97f4a7c15ULL;
            std::uint64_t z = (state ^ (state >> 30)) * 0xbf58476d1ce4e5b9ULL;
            z               = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
            z ^= (z >> 31);
            if (((r * 19 + g) % 389) == 0) {
                scale_row[g] = 0x0000u;
                std::memset(code_row + static_cast<std::size_t>(g * 32), 0, 32);
                continue;
            }
            const float sc = 0.0003f + static_cast<float>(z & 0x3ffu) * (0.0015f / 1023.0f);
            scale_row[g]   = f32_to_fp16_bits(sc);
            auto* dst_u64  = reinterpret_cast<std::uint64_t*>(code_row + static_cast<std::size_t>(g * 32));
            for (int w = 0; w < 4; ++w) {
                state += 0x9e3779b97f4a7c15ULL;
                std::uint64_t q = (state ^ (state >> 30)) * 0xbf58476d1ce4e5b9ULL;
                q               = (q ^ (q >> 27)) * 0x94d049bb133111ebULL;
                dst_u64[w]      = q ^ (q >> 31);
            }
        }
    }
    return f;
}

// Column-major BF16 activations [K, max_t] matching tests/ops/test_muse_projections.cpp.
std::vector<std::uint16_t> make_activations_bf16(int k, int max_t, std::uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-1.8f, 1.8f);
    std::vector<std::uint16_t> x(static_cast<std::size_t>(k) * static_cast<std::size_t>(max_t));
    for (std::uint16_t& w : x) {
        w = f32_to_bf16_bits(dist(rng));
    }
    // Preserve test_muse_projections.cpp boundary pattern in column 0 (zero group + outlier).
    if (k >= 22) {
        for (int i = 0; i < 16; ++i) x[static_cast<std::size_t>(i)] = f32_to_bf16_bits(0.0f);
        x[21] = f32_to_bf16_bits(10.0f);
    }
    return x;
}

// ---------------------------------------------------------------------------
// RAII USM Device Buffer & Timing Utilities
// ---------------------------------------------------------------------------

template <typename T>
class DeviceBuf {
public:
    DeviceBuf() = default;

    DeviceBuf(sycl::queue& q, std::size_t count, std::size_t alignment = 256)
        : q_(&q), count_(count) {
        if (count_ == 0) return;
        const std::size_t bytes = count_ * sizeof(T);
        ptr_ = static_cast<T*>(sycl::aligned_alloc_device(alignment, bytes, q));
        if (!ptr_) {
            std::ostringstream oss;
            oss << "sycl::aligned_alloc_device failed for " << bytes << " bytes ("
                << (static_cast<double>(bytes) / (1024.0 * 1024.0)) << " MiB)";
            throw std::runtime_error(oss.str());
        }
    }

    ~DeviceBuf() {
        if (ptr_ && q_) {
            sycl::free(ptr_, *q_);
        }
    }

    DeviceBuf(const DeviceBuf&)            = delete;
    DeviceBuf& operator=(const DeviceBuf&) = delete;

    DeviceBuf(DeviceBuf&& other) noexcept
        : q_(other.q_), ptr_(other.ptr_), count_(other.count_) {
        other.q_     = nullptr;
        other.ptr_   = nullptr;
        other.count_ = 0;
    }

    DeviceBuf& operator=(DeviceBuf&& other) noexcept {
        if (this != &other) {
            if (ptr_ && q_) sycl::free(ptr_, *q_);
            q_           = other.q_;
            ptr_         = other.ptr_;
            count_       = other.count_;
            other.q_     = nullptr;
            other.ptr_   = nullptr;
            other.count_ = 0;
        }
        return *this;
    }

    T* data() noexcept { return ptr_; }
    const T* data() const noexcept { return ptr_; }
    std::size_t size() const noexcept { return count_; }
    std::size_t bytes() const noexcept { return count_ * sizeof(T); }

private:
    sycl::queue* q_    = nullptr;
    T* ptr_            = nullptr;
    std::size_t count_ = 0;
};

struct TimingStats {
    double median_ns     = 0.0;
    double min_ns        = 0.0;
    double max_ns        = 0.0;
    bool used_gpu_events = false;
};

template <typename LaunchFn>
TimingStats benchmark_kernel(sycl::queue& q, int warmup, int iters, LaunchFn&& launch) {
    for (int i = 0; i < warmup; ++i) {
        sycl::event ev = launch();
        ev.wait_and_throw();
    }

    const bool can_profile = q.has_property<sycl::property::queue::enable_profiling>();
    bool use_events        = can_profile;
    std::vector<double> samples_ns;
    samples_ns.reserve(static_cast<std::size_t>(iters));

    for (int i = 0; i < iters; ++i) {
        const auto t0  = std::chrono::steady_clock::now();
        sycl::event ev = launch();
        ev.wait_and_throw();
        const auto t1 = std::chrono::steady_clock::now();

        double ns = 0.0;
        if (use_events) {
            try {
                const std::uint64_t start =
                    ev.get_profiling_info<sycl::info::event_profiling::command_start>();
                const std::uint64_t end =
                    ev.get_profiling_info<sycl::info::event_profiling::command_end>();
                if (end > start) {
                    ns = static_cast<double>(end - start);
                } else {
                    use_events = false;
                }
            } catch (...) {
                use_events = false;
            }
        }
        if (!use_events) {
            ns = std::chrono::duration<double, std::nano>(t1 - t0).count();
        }
        samples_ns.push_back(ns);
    }

    std::sort(samples_ns.begin(), samples_ns.end());
    TimingStats stats;
    stats.min_ns          = samples_ns.front();
    stats.max_ns          = samples_ns.back();
    stats.median_ns       = samples_ns[samples_ns.size() / 2];
    stats.used_gpu_events = use_events;
    return stats;
}

// End-to-end 2-stage pipeline timer (e.g. dynamic activation quant/transpose + GEMM).
// Measures full GPU span from first event start to last event end so prep cost is never hidden.
template <typename LaunchPairFn>
TimingStats benchmark_pipeline(sycl::queue& q, int warmup, int iters, LaunchPairFn&& launch) {
    for (int i = 0; i < warmup; ++i) {
        std::pair<sycl::event, sycl::event> evs = launch();
        evs.second.wait_and_throw();
    }

    const bool can_profile = q.has_property<sycl::property::queue::enable_profiling>();
    bool use_events        = can_profile;
    std::vector<double> samples_ns;
    samples_ns.reserve(static_cast<std::size_t>(iters));

    for (int i = 0; i < iters; ++i) {
        const auto t0                           = std::chrono::steady_clock::now();
        std::pair<sycl::event, sycl::event> evs = launch();
        evs.second.wait_and_throw();
        const auto t1 = std::chrono::steady_clock::now();

        double ns = 0.0;
        if (use_events) {
            try {
                const std::uint64_t start =
                    evs.first.get_profiling_info<sycl::info::event_profiling::command_start>();
                const std::uint64_t end =
                    evs.second.get_profiling_info<sycl::info::event_profiling::command_end>();
                if (end > start) {
                    ns = static_cast<double>(end - start);
                } else {
                    use_events = false;
                }
            } catch (...) {
                use_events = false;
            }
        }
        if (!use_events) {
            ns = std::chrono::duration<double, std::nano>(t1 - t0).count();
        }
        samples_ns.push_back(ns);
    }

    std::sort(samples_ns.begin(), samples_ns.end());
    TimingStats stats;
    stats.min_ns          = samples_ns.front();
    stats.max_ns          = samples_ns.back();
    stats.median_ns       = samples_ns[samples_ns.size() / 2];
    stats.used_gpu_events = use_events;
    return stats;
}

// ---------------------------------------------------------------------------
// Section 1: Runtime-Loaded Level Zero Sysman + DXGI VRAM Readout + SYCL Probe
// ---------------------------------------------------------------------------

namespace l0_abi {

using ze_result_t             = std::uint32_t;
using ze_bool_t               = std::uint8_t;
using zes_init_flags_t        = std::uint32_t;
using zes_structure_type_t    = std::uint32_t;
using zes_mem_type_t          = std::uint32_t;
using zes_mem_loc_t           = std::uint32_t;
using zes_mem_health_t        = std::uint32_t;
using zes_engine_type_flags_t = std::uint32_t;
using zes_driver_handle_t     = void*;
using zes_device_handle_t     = void*;
using zes_mem_handle_t        = void*;

constexpr ze_result_t ZE_RESULT_SUCCESS                  = 0u;
constexpr zes_structure_type_t ZES_STYPE_MEM_PROPERTIES  = 0x0bu;
constexpr zes_structure_type_t ZES_STYPE_PROCESS_STATE   = 0x16u;
constexpr zes_structure_type_t ZES_STYPE_MEM_STATE       = 0x1eu;
constexpr zes_mem_loc_t ZES_MEM_LOC_SYSTEM               = 0u;
constexpr zes_mem_loc_t ZES_MEM_LOC_DEVICE               = 1u;

struct zes_mem_properties_t {
    zes_structure_type_t stype;
    void* pNext;
    zes_mem_type_t type;
    ze_bool_t onSubdevice;
    std::uint32_t subdeviceId;
    zes_mem_loc_t location;
    std::uint64_t physicalSize;
    std::int32_t busWidth;
    std::int32_t numChannels;
};

struct zes_mem_state_t {
    zes_structure_type_t stype;
    void* pNext;
    zes_mem_health_t health;
    std::uint64_t free;
    std::uint64_t size;
};

struct zes_process_state_t {
    zes_structure_type_t stype;
    const void* pNext;
    std::uint32_t processId;
    std::uint64_t memSize;
    std::uint64_t sharedSize;
    zes_engine_type_flags_t engines;
};

static_assert(sizeof(zes_mem_properties_t) == 48, "zes_mem_properties_t ABI size mismatch");
static_assert(offsetof(zes_mem_properties_t, physicalSize) == 32,
              "zes_mem_properties_t::physicalSize offset mismatch");
static_assert(sizeof(zes_mem_state_t) == 40, "zes_mem_state_t ABI size mismatch");
static_assert(offsetof(zes_mem_state_t, free) == 24, "zes_mem_state_t::free offset mismatch");
static_assert(sizeof(zes_process_state_t) == 48, "zes_process_state_t ABI size mismatch");
static_assert(offsetof(zes_process_state_t, memSize) == 24,
              "zes_process_state_t::memSize offset mismatch");

const char* mem_type_name(zes_mem_type_t t) noexcept {
    switch (t) {
    case 0: return "HBM";
    case 1: return "DDR";
    case 2: return "DDR3";
    case 3: return "DDR4";
    case 4: return "DDR5";
    case 5: return "LPDDR";
    case 6: return "LPDDR3";
    case 7: return "LPDDR4";
    case 8: return "LPDDR5";
    case 9: return "SRAM";
    case 10: return "L1";
    case 11: return "L3";
    case 12: return "GRF";
    case 13: return "SLM";
    case 14: return "GDDR4";
    case 15: return "GDDR5";
    case 16: return "GDDR5X";
    case 17: return "GDDR6";
    case 18: return "GDDR6X";
    case 19: return "GDDR7";
    case 20: return "LPDDR5X";
    case 21: return "HBM2";
    case 22: return "DDR2";
    case 23: return "HBM2E";
    case 24: return "HBM3";
    case 25: return "HBM3E";
    case 26: return "HBM4";
    case 27: return "LPDDR6";
    default: return "UNKNOWN";
    }
}

const char* mem_loc_name(zes_mem_loc_t loc) noexcept {
    switch (loc) {
    case ZES_MEM_LOC_SYSTEM: return "SYSTEM";
    case ZES_MEM_LOC_DEVICE: return "DEVICE";
    default: return "UNKNOWN";
    }
}

const char* mem_health_name(zes_mem_health_t h) noexcept {
    switch (h) {
    case 0: return "UNKNOWN";
    case 1: return "OK";
    case 2: return "DEGRADED";
    case 3: return "CRITICAL";
    case 4: return "REPLACE";
    default: return "OTHER";
    }
}

void probe_sysman_vram() {
    std::printf("\n[Probe] Level Zero Sysman VRAM Readout:\n");

#if defined(_WIN32)
    // Intentionally never FreeLibrary() to avoid Windows Loader Lock races on exit.
    HMODULE lib = LoadLibraryExW(L"ze_loader.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (!lib) {
        lib = LoadLibraryW(L"ze_loader.dll");
    }
    if (!lib) {
        std::printf("  ze_loader.dll not found (GetLastError=%lu)\n",
                    static_cast<unsigned long>(GetLastError()));
        return;
    }
    auto resolve = [lib](const char* sym) -> void* {
        return reinterpret_cast<void*>(GetProcAddress(lib, sym));
    };
#else
    void* lib = dlopen("libze_loader.so.1", RTLD_NOW);
    if (!lib) lib = dlopen("libze_loader.so", RTLD_NOW);
    if (!lib) {
        std::printf("  libze_loader.so.1 not found\n");
        return;
    }
    auto resolve = [lib](const char* sym) -> void* { return dlsym(lib, sym); };
#endif

    using FnZesInit            = ze_result_t (*)(zes_init_flags_t);
    using FnZesDriverGet       = ze_result_t (*)(std::uint32_t*, zes_driver_handle_t*);
    using FnZesDeviceGet       = ze_result_t (*)(zes_driver_handle_t, std::uint32_t*, zes_device_handle_t*);
    using FnZesEnumMem         = ze_result_t (*)(zes_device_handle_t, std::uint32_t*, zes_mem_handle_t*);
    using FnZesMemGetProps     = ze_result_t (*)(zes_mem_handle_t, zes_mem_properties_t*);
    using FnZesMemGetState     = ze_result_t (*)(zes_mem_handle_t, zes_mem_state_t*);
    using FnZesDevProcGetState = ze_result_t (*)(zes_device_handle_t, std::uint32_t*, zes_process_state_t*);

    auto fn_init      = reinterpret_cast<FnZesInit>(resolve("zesInit"));
    auto fn_drv_get   = reinterpret_cast<FnZesDriverGet>(resolve("zesDriverGet"));
    auto fn_dev_get   = reinterpret_cast<FnZesDeviceGet>(resolve("zesDeviceGet"));
    auto fn_enum_mem  = reinterpret_cast<FnZesEnumMem>(resolve("zesDeviceEnumMemoryModules"));
    auto fn_mem_props = reinterpret_cast<FnZesMemGetProps>(resolve("zesMemoryGetProperties"));
    auto fn_mem_state = reinterpret_cast<FnZesMemGetState>(resolve("zesMemoryGetState"));
    auto fn_dev_procs = reinterpret_cast<FnZesDevProcGetState>(resolve("zesDeviceProcessesGetState"));

    if (!fn_init || !fn_drv_get || !fn_dev_get || !fn_enum_mem || !fn_mem_props || !fn_mem_state) {
        std::printf("  ze_loader loaded, but required zes* entry points are missing.\n");
        return;
    }

    const ze_result_t init_rc = fn_init(0u);
    if (init_rc != ZE_RESULT_SUCCESS) {
        std::printf("  zesInit(0) failed: 0x%08x\n", init_rc);
        return;
    }

    std::uint32_t drv_count = 0;
    if (fn_drv_get(&drv_count, nullptr) != ZE_RESULT_SUCCESS || drv_count == 0) {
        std::printf("  zesDriverGet returned 0 drivers.\n");
        return;
    }
    std::vector<zes_driver_handle_t> drivers(drv_count, nullptr);
    fn_drv_get(&drv_count, drivers.data());

    for (std::uint32_t d = 0; d < drv_count; ++d) {
        std::uint32_t dev_count = 0;
        if (fn_dev_get(drivers[d], &dev_count, nullptr) != ZE_RESULT_SUCCESS || dev_count == 0) {
            continue;
        }
        std::vector<zes_device_handle_t> devs(dev_count, nullptr);
        fn_dev_get(drivers[d], &dev_count, devs.data());

        for (std::uint32_t i = 0; i < dev_count; ++i) {
            std::uint32_t mem_count = 0;
            if (fn_enum_mem(devs[i], &mem_count, nullptr) != ZE_RESULT_SUCCESS || mem_count == 0) {
                std::printf("  Sysman driver %u device %u: 0 memory modules\n", d, i);
                continue;
            }
            std::vector<zes_mem_handle_t> mems(mem_count, nullptr);
            fn_enum_mem(devs[i], &mem_count, mems.data());

            bool has_root_dev_mem = false;
            struct ModInfo {
                zes_mem_properties_t props;
                zes_mem_state_t state;
                bool state_ok;
            };
            std::vector<ModInfo> mods;
            mods.reserve(mem_count);

            for (std::uint32_t m = 0; m < mem_count; ++m) {
                ModInfo info{};
                info.props.stype = ZES_STYPE_MEM_PROPERTIES;
                info.props.pNext = nullptr;
                if (fn_mem_props(mems[m], &info.props) != ZE_RESULT_SUCCESS) continue;

                info.state.stype = ZES_STYPE_MEM_STATE;
                info.state.pNext = nullptr;
                info.state_ok    = (fn_mem_state(mems[m], &info.state) == ZE_RESULT_SUCCESS);
                if (info.props.location == ZES_MEM_LOC_DEVICE && info.props.onSubdevice == 0) {
                    has_root_dev_mem = true;
                }
                mods.push_back(info);
            }

            std::uint64_t total_dev = 0;
            std::uint64_t free_dev  = 0;
            constexpr double kMiB   = 1024.0 * 1024.0;
            constexpr double kGiB   = 1024.0 * 1024.0 * 1024.0;

            for (std::size_t m = 0; m < mods.size(); ++m) {
                const auto& p = mods[m].props;
                const auto& s = mods[m].state;
                const std::uint64_t used = (mods[m].state_ok && s.size >= s.free) ? (s.size - s.free) : 0;
                std::printf(
                    "  Sysman drv=%u dev=%u mod=%zu: type=%s loc=%s onSubdev=%u(id=%u) "
                    "phys=%.2f GiB bus=%dbit ch=%d health=%s size=%.0f MiB free=%.0f MiB used=%.0f MiB\n",
                    d, i, m, mem_type_name(p.type), mem_loc_name(p.location),
                    static_cast<unsigned>(p.onSubdevice), p.subdeviceId,
                    static_cast<double>(p.physicalSize) / kGiB, p.busWidth, p.numChannels,
                    mods[m].state_ok ? mem_health_name(s.health) : "ERR",
                    mods[m].state_ok ? static_cast<double>(s.size) / kMiB : 0.0,
                    mods[m].state_ok ? static_cast<double>(s.free) / kMiB : 0.0,
                    static_cast<double>(used) / kMiB);

                // Avoid double-counting root + subdevice memory modules on the same device.
                const bool include_mod =
                    (p.location == ZES_MEM_LOC_DEVICE) &&
                    (!has_root_dev_mem || p.onSubdevice == 0) && mods[m].state_ok;
                if (include_mod) {
                    total_dev += s.size;
                    free_dev += s.free;
                }
            }

            if (total_dev > 0) {
                const std::uint64_t used_dev = total_dev >= free_dev ? (total_dev - free_dev) : 0;
                std::printf(
                    "  => Sysman Aggregate DEVICE VRAM (drv=%u dev=%u): total=%.2f GiB (%.0f MiB), "
                    "free=%.2f GiB (%.0f MiB), used=%.2f GiB (%.0f MiB)\n",
                    d, i, static_cast<double>(total_dev) / kGiB,
                    static_cast<double>(total_dev) / kMiB, static_cast<double>(free_dev) / kGiB,
                    static_cast<double>(free_dev) / kMiB, static_cast<double>(used_dev) / kGiB,
                    static_cast<double>(used_dev) / kMiB);
            }

            if (fn_dev_procs) {
                std::uint32_t proc_count = 0;
                if (fn_dev_procs(devs[i], &proc_count, nullptr) == ZE_RESULT_SUCCESS &&
                    proc_count > 0) {
                    std::vector<zes_process_state_t> procs(proc_count);
                    for (auto& pr : procs) {
                        pr.stype = ZES_STYPE_PROCESS_STATE;
                        pr.pNext = nullptr;
                    }
                    if (fn_dev_procs(devs[i], &proc_count, procs.data()) == ZE_RESULT_SUCCESS) {
                        std::printf("  => Sysman Active Processes: %u\n", proc_count);
                    }
                }
            }
        }
    }
}

} // namespace l0_abi

void probe_dxgi_vram() {
    std::printf("\n[Probe] Windows DXGI VRAM Readout:\n");
#if defined(_WIN32)
    HMODULE dxgi_mod = LoadLibraryExW(L"dxgi.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (!dxgi_mod) {
        std::printf("  dxgi.dll not available (GetLastError=%lu)\n",
                    static_cast<unsigned long>(GetLastError()));
        return;
    }
#if defined(_M_IX86)
    using FnCreateDXGIFactory1 = HRESULT(WINAPI*)(REFIID, void**);
#else
    using FnCreateDXGIFactory1 = HRESULT (*)(REFIID, void**);
#endif
    auto fn_create =
        reinterpret_cast<FnCreateDXGIFactory1>(GetProcAddress(dxgi_mod, "CreateDXGIFactory1"));
    if (!fn_create) {
        std::printf("  CreateDXGIFactory1 not found in dxgi.dll\n");
        return;
    }

    IDXGIFactory1* factory = nullptr;
    if (FAILED(fn_create(__uuidof(IDXGIFactory1), reinterpret_cast<void**>(&factory))) ||
        !factory) {
        std::printf("  CreateDXGIFactory1 failed\n");
        return;
    }

    constexpr double kMiB = 1024.0 * 1024.0;
    constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
    std::vector<std::uint64_t> seen_luids;
    IDXGIAdapter1* adapter = nullptr;
    for (UINT idx = 0; factory->EnumAdapters1(idx, &adapter) != DXGI_ERROR_NOT_FOUND; ++idx) {
        DXGI_ADAPTER_DESC1 desc{};
        if (SUCCEEDED(adapter->GetDesc1(&desc))) {
            const bool is_sw = (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) != 0;
            const std::uint64_t luid_key =
                (static_cast<std::uint64_t>(static_cast<std::uint32_t>(desc.AdapterLuid.HighPart))
                 << 32) |
                static_cast<std::uint64_t>(desc.AdapterLuid.LowPart);
            const bool dup_luid =
                std::find(seen_luids.begin(), seen_luids.end(), luid_key) != seen_luids.end();
            if (!dup_luid) seen_luids.push_back(luid_key);

            char name_utf8[256]{};
            WideCharToMultiByte(CP_UTF8, 0, desc.Description, -1, name_utf8,
                                static_cast<int>(sizeof(name_utf8)), nullptr, nullptr);
            std::printf("  Adapter[%u]: %s (VID=0x%04x DID=0x%04x LUID=0x%llx%s%s)\n", idx,
                        name_utf8, desc.VendorId, desc.DeviceId,
                        static_cast<unsigned long long>(luid_key), is_sw ? ", SOFTWARE" : "",
                        dup_luid ? ", DUPLICATE_LUID" : "");
            std::printf("    DedicatedVideo=%.2f GiB (%.0f MiB), SharedSystem=%.2f GiB\n",
                        static_cast<double>(desc.DedicatedVideoMemory) / kGiB,
                        static_cast<double>(desc.DedicatedVideoMemory) / kMiB,
                        static_cast<double>(desc.SharedSystemMemory) / kGiB);

            IDXGIAdapter3* adapter3 = nullptr;
            if (!is_sw &&
                SUCCEEDED(adapter->QueryInterface(__uuidof(IDXGIAdapter3),
                                                  reinterpret_cast<void**>(&adapter3))) &&
                adapter3) {
                DXGI_QUERY_VIDEO_MEMORY_INFO local_info{};
                if (SUCCEEDED(adapter3->QueryVideoMemoryInfo(
                        0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &local_info))) {
                    const std::uint64_t headroom =
                        local_info.Budget > local_info.CurrentUsage
                            ? (local_info.Budget - local_info.CurrentUsage)
                            : 0ULL;
                    std::printf(
                        "    DXGI LOCAL: Budget=%.0f MiB (%.2f GiB), Usage=%.0f MiB, "
                        "Headroom=%.0f MiB (%.2f GiB), AvailRes=%.0f MiB\n",
                        static_cast<double>(local_info.Budget) / kMiB,
                        static_cast<double>(local_info.Budget) / kGiB,
                        static_cast<double>(local_info.CurrentUsage) / kMiB,
                        static_cast<double>(headroom) / kMiB,
                        static_cast<double>(headroom) / kGiB,
                        static_cast<double>(local_info.AvailableForReservation) / kMiB);
                }
                adapter3->Release();
            }
        }
        adapter->Release();
        adapter = nullptr;
    }
    factory->Release();
#else
    std::printf("  (DXGI is Windows-only; skipped on non-Windows host)\n");
#endif
}

const char* matrix_type_name(sycl_matrix::matrix_type mt) noexcept {
    using mt_t = sycl_matrix::matrix_type;
    switch (mt) {
    case mt_t::bf16: return "bf16";
    case mt_t::fp16: return "fp16";
    case mt_t::tf32: return "tf32";
    case mt_t::fp32: return "fp32";
    case mt_t::fp64: return "fp64";
    case mt_t::sint8: return "sint8";
    case mt_t::sint16: return "sint16";
    case mt_t::sint32: return "sint32";
    case mt_t::sint64: return "sint64";
    case mt_t::uint8: return "uint8";
    case mt_t::uint16: return "uint16";
    case mt_t::uint32: return "uint32";
    case mt_t::uint64: return "uint64";
    default: return "other";
    }
}

const char* backend_name(sycl::backend b) noexcept {
    switch (b) {
    case sycl::backend::ext_oneapi_level_zero: return "level_zero";
    case sycl::backend::opencl: return "opencl";
    case sycl::backend::ext_oneapi_cuda: return "cuda";
    case sycl::backend::ext_oneapi_hip: return "hip";
    default: return "other";
    }
}

struct DeviceProbeInfo {
    std::uint32_t max_compute_units = 0;
    std::size_t xe_cores_est        = 32;
    std::size_t local_mem_bytes     = 0;
    bool supports_sg16              = false;
    bool supports_bf16_xmx_8x16x16  = false;
    bool supports_int8_xmx_8x16x32  = false;
};

sycl::device select_b70_device(int requested_index) {
    const auto gpus = sycl::device::get_devices(sycl::info::device_type::gpu);
    if (gpus.empty()) {
        throw std::runtime_error("No SYCL GPU devices found.");
    }
    if (requested_index >= 0) {
        if (static_cast<std::size_t>(requested_index) >= gpus.size()) {
            throw std::out_of_range("--device index exceeds available SYCL GPU count");
        }
        return gpus[static_cast<std::size_t>(requested_index)];
    }

    int best_idx   = 0;
    int best_score = -1;
    for (std::size_t i = 0; i < gpus.size(); ++i) {
        const auto& dev     = gpus[i];
        int score           = 0;
        const auto vendor   = dev.get_info<sycl::info::device::vendor_id>();
        const auto name     = dev.get_info<sycl::info::device::name>();
        const auto backend  = dev.get_backend();
        if (backend == sycl::backend::ext_oneapi_level_zero) score += 100;
        if (vendor == 0x8086u) score += 50;
        if (name.find("B70") != std::string::npos || name.find("b70") != std::string::npos) {
            score += 40;
        } else if (name.find("Arc") != std::string::npos || name.find("e223") != std::string::npos) {
            score += 20;
        }
        if (dev.get_info<sycl::info::device::global_mem_size>() >=
            (std::size_t{16} << 30)) {
            score += 10;
        }
        if (score > best_score) {
            best_score = score;
            best_idx   = static_cast<int>(i);
        }
    }
    return gpus[static_cast<std::size_t>(best_idx)];
}

DeviceProbeInfo run_device_probe(const sycl::device& dev) {
    DeviceProbeInfo info;
    std::printf("========================================================================\n");
    std::printf("SECTION 1: Device & Hardware Probe\n");
    std::printf("========================================================================\n");

    const auto all_gpus = sycl::device::get_devices(sycl::info::device_type::gpu);
    std::printf("[SYCL] Discovered %zu GPU device(s):\n", all_gpus.size());
    for (std::size_t i = 0; i < all_gpus.size(); ++i) {
        const auto& d = all_gpus[i];
        std::printf("  [%zu] %s (backend=%s, vendor_id=0x%04x, driver=%s)%s\n", i,
                    d.get_info<sycl::info::device::name>().c_str(), backend_name(d.get_backend()),
                    d.get_info<sycl::info::device::vendor_id>(),
                    d.get_info<sycl::info::device::driver_version>().c_str(),
                    (d == dev) ? "  <-- SELECTED" : "");
    }

    const auto max_cu      = dev.get_info<sycl::info::device::max_compute_units>();
    const auto max_clk     = dev.get_info<sycl::info::device::max_clock_frequency>();
    const auto global_mem  = dev.get_info<sycl::info::device::global_mem_size>();
    const auto max_alloc   = dev.get_info<sycl::info::device::max_mem_alloc_size>();
    const auto cache_bytes = dev.get_info<sycl::info::device::global_mem_cache_size>();
    const auto slm_bytes   = dev.get_info<sycl::info::device::local_mem_size>();
    const auto max_wg      = dev.get_info<sycl::info::device::max_work_group_size>();
    const auto sg_sizes    = dev.get_info<sycl::info::device::sub_group_sizes>();

    info.max_compute_units = max_cu;
    // Level Zero typically reports XVE count (32 Xe2-Cores * 8 XVEs = 256); normalize cleanly.
    info.xe_cores_est      = (max_cu >= 128u) ? (max_cu / 8u) : std::max<std::size_t>(1, max_cu);
    info.local_mem_bytes   = slm_bytes;

    std::printf("\n[SYCL] Selected Device Properties:\n");
    std::printf("  Name                 : %s\n", dev.get_info<sycl::info::device::name>().c_str());
    std::printf("  Vendor / Vendor ID   : %s (0x%04x)\n",
                dev.get_info<sycl::info::device::vendor>().c_str(),
                dev.get_info<sycl::info::device::vendor_id>());
    std::printf("  Driver / Backend     : %s (%s)\n",
                dev.get_info<sycl::info::device::driver_version>().c_str(),
                backend_name(dev.get_backend()));
    std::printf("  max_compute_units    : %u (est. Xe2-Cores: %zu)\n", max_cu, info.xe_cores_est);
    std::printf("  max_clock_frequency  : %u MHz\n", max_clk);
    std::printf("  global_mem_size      : %.2f GiB (%llu bytes)\n",
                static_cast<double>(global_mem) / (1024.0 * 1024.0 * 1024.0),
                static_cast<unsigned long long>(global_mem));
    std::printf("  max_mem_alloc_size   : %.2f GiB (%llu bytes)\n",
                static_cast<double>(max_alloc) / (1024.0 * 1024.0 * 1024.0),
                static_cast<unsigned long long>(max_alloc));
    std::printf("  global_mem_cache_size: %.2f MiB\n",
                static_cast<double>(cache_bytes) / (1024.0 * 1024.0));
    std::printf("  local_mem_size (SLM) : %zu bytes (%.1f KiB) %s\n", slm_bytes,
                static_cast<double>(slm_bytes) / 1024.0,
                (slm_bytes >= 128u * 1024u) ? "[OK >= 128 KiB]" : "[WARN < 128 KiB]");
    std::printf("  max_work_group_size  : %zu\n", max_wg);

    std::printf("  sub_group_sizes      : [");
    for (std::size_t i = 0; i < sg_sizes.size(); ++i) {
        if (sg_sizes[i] == 16) info.supports_sg16 = true;
        std::printf("%s%zu", i ? ", " : "", sg_sizes[i]);
    }
    std::printf("] %s\n", info.supports_sg16 ? "[SG16 OK]" : "[WARN SG16 MISSING]");

    if (dev.has(sycl::aspect::ext_intel_free_memory)) {
        const auto free_mem = dev.get_info<sycl::ext::intel::info::device::free_memory>();
        std::printf("  ext_intel_free_memory: %.2f GiB (%.0f MiB)\n",
                    static_cast<double>(free_mem) / (1024.0 * 1024.0 * 1024.0),
                    static_cast<double>(free_mem) / (1024.0 * 1024.0));
    } else {
        std::printf("  ext_intel_free_memory: not supported\n");
    }

    // Matrix combinations query
    std::printf("\n[SYCL] info::device::matrix_combinations:\n");
    try {
        const auto combos =
            dev.get_info<sycl::ext::oneapi::experimental::info::device::matrix_combinations>();
        if (combos.empty()) {
            std::printf("  (empty list returned — driver/runtime may not expose XMX matrix info)\n");
        } else {
            for (std::size_t i = 0; i < combos.size(); ++i) {
                const auto& c = combos[i];
                char m_str[16], n_str[16], k_str[16];
                if (c.msize != 0) std::snprintf(m_str, sizeof(m_str), "M= %2zu", c.msize);
                else std::snprintf(m_str, sizeof(m_str), "M<=%2zu", c.max_msize);
                if (c.nsize != 0) std::snprintf(n_str, sizeof(n_str), "N= %2zu", c.nsize);
                else std::snprintf(n_str, sizeof(n_str), "N<=%2zu", c.max_nsize);
                if (c.ksize != 0) std::snprintf(k_str, sizeof(k_str), "K= %2zu", c.ksize);
                else std::snprintf(k_str, sizeof(k_str), "K<=%2zu", c.max_ksize);
                std::printf("  [%2zu] %s %s %s | A=%-6s B=%-6s C=%-6s D=%-6s\n", i, m_str, n_str,
                            k_str, matrix_type_name(c.atype), matrix_type_name(c.btype),
                            matrix_type_name(c.ctype), matrix_type_name(c.dtype));

                const bool bf16_f32 =
                    (c.atype == sycl_matrix::matrix_type::bf16 &&
                     c.btype == sycl_matrix::matrix_type::bf16 &&
                     c.ctype == sycl_matrix::matrix_type::fp32 &&
                     c.dtype == sycl_matrix::matrix_type::fp32);
                const bool m_ok   = (c.msize == 8) || (c.msize == 0 && c.max_msize >= 8);
                const bool n_ok   = (c.nsize == 16) || (c.nsize == 0 && c.max_nsize >= 16);
                const bool k16_ok = (c.ksize == 16) || (c.ksize == 0 && c.max_ksize >= 16);
                const bool k32_ok = (c.ksize == 32) || (c.ksize == 0 && c.max_ksize >= 32);
                if (bf16_f32 && m_ok && n_ok && k16_ok) {
                    info.supports_bf16_xmx_8x16x16 = true;
                }
                const bool int8_i32 =
                    (c.atype == sycl_matrix::matrix_type::sint8 &&
                     c.btype == sycl_matrix::matrix_type::sint8 &&
                     c.ctype == sycl_matrix::matrix_type::sint32 &&
                     c.dtype == sycl_matrix::matrix_type::sint32);
                if (int8_i32 && m_ok && n_ok && k32_ok) {
                    info.supports_int8_xmx_8x16x32 = true;
                }
            }
            std::printf("  => BF16xBF16->FP32 8x16x16 joint_matrix support: %s\n",
                        info.supports_bf16_xmx_8x16x16 ? "YES" : "NO (check combo list above)");
            std::printf("  => INT8xINT8->INT32 8x16x32 joint_matrix support: %s\n",
                        info.supports_int8_xmx_8x16x32 ? "YES" : "NO (check combo list above)");
            std::printf("  => INT4 / packed-INT4 joint_matrix support     : NO "
                        "(not in SYCL matrix_type/matrix_combinations; native s4/u4 XMX probed via Intel ESIMD in Section 3c)\n");
        }
    } catch (const sycl::exception& e) {
        std::printf("  matrix_combinations query threw sycl::exception: %s\n", e.what());
    }

    // Immediate command list probe
    std::printf("\n[Level Zero] Immediate Command List Status:\n");
    const auto print_env = [](const char* name) {
#if defined(_WIN32)
        char* val      = nullptr;
        std::size_t sz = 0;
        if (_dupenv_s(&val, &sz, name) == 0 && val != nullptr) {
            std::printf("  %-46s = %s\n", name, val);
            std::free(val);
        } else {
            std::printf("  %-46s = <unset>\n", name);
        }
#else
        const char* val = std::getenv(name);
        std::printf("  %-46s = %s\n", name, val ? val : "<unset>");
#endif
    };
    print_env("SYCL_PI_LEVEL_ZERO_USE_IMMEDIATE_COMMANDLISTS");
    print_env("UR_L0_USE_IMMEDIATE_COMMANDLISTS");
    print_env("SYCL_UR_USE_LEVEL_ZERO_V2");
    print_env("ONEAPI_DEVICE_SELECTOR");

#if defined(SYCL_EXT_INTEL_QUEUE_IMMEDIATE_COMMAND_LIST)
    try {
        sycl::queue imm_q(dev, sycl::property_list{
                                   sycl::property::queue::in_order{},
                                   sycl::ext::intel::property::queue::immediate_command_list{}});
        const bool has_imm =
            imm_q.has_property<sycl::ext::intel::property::queue::immediate_command_list>();
        std::printf("  ext::intel::property::queue::immediate_command_list: %s\n",
                    has_imm ? "ACCEPTED (supported)" : "NOT REPORTED");
    } catch (const sycl::exception& e) {
        std::printf("  ext::intel::property::queue::immediate_command_list: FAILED (%s)\n", e.what());
    }
#else
    std::printf("  SYCL_EXT_INTEL_QUEUE_IMMEDIATE_COMMAND_LIST macro not defined in headers\n");
#endif

    // Runtime-loaded Sysman + DXGI VRAM readout
    l0_abi::probe_sysman_vram();
    probe_dxgi_vram();

    return info;
}

// ---------------------------------------------------------------------------
// Section 2: Cold GDDR6 Streaming Read Bandwidth (>= 256 MiB, uint4)
// ---------------------------------------------------------------------------

struct Gddr6FillKernel;
struct Gddr6ReadU128Kernel;

void run_gddr6_bandwidth(sycl::queue& q, const DeviceProbeInfo& probe, const Options& opt) {
    std::printf("\n========================================================================\n");
    std::printf("SECTION 2: GDDR6 Streaming Read Bandwidth (Nominal: %.1f GB/s)\n",
                kNominalMemoryGbs);
    std::printf("========================================================================\n");

    const std::size_t bytes     = opt.bw_mib * 1024ULL * 1024ULL;
    const std::size_t vec_count = bytes / sizeof(sycl::uint4);
    std::printf("Cold read buffer: %zu MiB (%zu uint4 vectors, 256B-aligned)\n", opt.bw_mib,
                vec_count);

    DeviceBuf<sycl::uint4> d_src(q, vec_count);

    // Non-repeating fill so the memory controller cannot compress/bypass zero pages.
    {
        constexpr std::size_t kInitWg   = 256;
        const std::size_t init_wgs      = std::min<std::size_t>(4096, (vec_count + kInitWg - 1) / kInitWg);
        sycl::uint4* dst                = d_src.data();
        q.submit([&](sycl::handler& cgh) {
             cgh.parallel_for<Gddr6FillKernel>(
                 sycl::nd_range<1>{init_wgs * kInitWg, kInitWg},
                 [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                     const std::size_t tid    = it.get_global_linear_id();
                     const std::size_t stride = it.get_global_range(0);
                     for (std::size_t i = tid; i < vec_count; i += stride) {
                         const std::uint32_t idx = static_cast<std::uint32_t>(i);
                         dst[i] = sycl::uint4(
                             0x55aa55aau ^ (idx * 0x9e3779b9u),
                             0xaa55aa55u ^ (idx * 0x85ebca6bu),
                             0x31415926u ^ (idx * 0xc2b2ae35u),
                             0x27182818u ^ (idx * 0x27d4eb2fu));
                     }
                 });
         }).wait_and_throw();
    }

    static constexpr std::size_t kWgThreads = 256;
    const std::size_t wg_multipliers[]      = {4, 8, 16, 32, 64};

    std::printf("%-14s %10s %10s %10s %10s %10s %10s\n",
                "WGs (perCore)", "med ms", "med GB/s", "min GB/s", "max GB/s", "% of 608",
                "timer");
    std::printf("--------------------------------------------------------------------------------\n");

    double best_med_gbs       = 0.0;
    std::size_t best_wgs      = 0;
    sycl::uint4 witness_check(0u, 0u, 0u, 0u);

    for (std::size_t mult : wg_multipliers) {
        const std::size_t num_wgs = probe.xe_cores_est * mult;
        DeviceBuf<sycl::uint4> d_chk(q, num_wgs);
        const sycl::uint4* src = d_src.data();
        sycl::uint4* chk       = d_chk.data();

        const TimingStats st = benchmark_kernel(q, opt.warmup, opt.iters, [&]() {
            return q.submit([&](sycl::handler& cgh) {
                sycl::local_accessor<sycl::uint4, 1> smem(sycl::range<1>{kWgThreads / 16}, cgh);
                cgh.parallel_for<Gddr6ReadU128Kernel>(
                    sycl::nd_range<1>{num_wgs * kWgThreads, kWgThreads},
                    [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                        const std::size_t tid    = it.get_global_linear_id();
                        const std::size_t stride = it.get_global_range(0);
                        sycl::uint4 acc0(0u), acc1(0u), acc2(0u), acc3(0u);

                        std::size_t i = tid;
                        for (; i + 3 * stride < vec_count; i += 4 * stride) {
                            acc0 += src[i];
                            acc1 += src[i + stride];
                            acc2 += src[i + 2 * stride];
                            acc3 += src[i + 3 * stride];
                        }
                        for (; i < vec_count; i += stride) {
                            acc0 += src[i];
                        }
                        const sycl::uint4 total = (acc0 + acc1) + (acc2 + acc3);

                        auto sg = it.get_sub_group();
                        const std::uint32_t sx = sycl::reduce_over_group(sg, total.x(), sycl::plus<std::uint32_t>());
                        const std::uint32_t sy = sycl::reduce_over_group(sg, total.y(), sycl::plus<std::uint32_t>());
                        const std::uint32_t sz = sycl::reduce_over_group(sg, total.z(), sycl::plus<std::uint32_t>());
                        const std::uint32_t sw = sycl::reduce_over_group(sg, total.w(), sycl::plus<std::uint32_t>());

                        const std::size_t sg_id = sg.get_group_linear_id();
                        if (sg.leader()) {
                            smem[sg_id] = sycl::uint4(sx, sy, sz, sw);
                        }
                        sycl::group_barrier(it.get_group());
                        if (it.get_local_linear_id() == 0) {
                            sycl::uint4 wg_sum(0u);
                            for (std::size_t s = 0; s < kWgThreads / 16; ++s) {
                                wg_sum += smem[s];
                            }
                            chk[it.get_group_linear_id()] = wg_sum;
                        }
                    });
            });
        });

        // bytes / ns == GB/s (decimal 1e9 B/s, matching roofline.h and hbm_bandwidth_probe.cu).
        const double med_gbs = static_cast<double>(bytes) / st.median_ns;
        const double min_gbs = static_cast<double>(bytes) / st.max_ns;
        const double max_gbs = static_cast<double>(bytes) / st.min_ns;

        char label[32];
        std::snprintf(label, sizeof(label), "%zu (%zux)", num_wgs, mult);
        std::printf("%-14s %10.3f %10.1f %10.1f %10.1f %9.1f%% %10s\n", label,
                    st.median_ns * 1e-6, med_gbs, min_gbs, max_gbs,
                    med_gbs / kNominalMemoryGbs * 100.0,
                    st.used_gpu_events ? "gpu_event" : "host_clk");

        if (med_gbs > best_med_gbs) {
            best_med_gbs = med_gbs;
            best_wgs     = num_wgs;
            q.memcpy(&witness_check, d_chk.data(), sizeof(sycl::uint4)).wait_and_throw();
        }
    }

    std::printf("=> Peak GDDR6 Streaming Read (median): %.2f GB/s (%.1f%% of %.1f GB/s) @ %zu WGs\n",
                best_med_gbs, best_med_gbs / kNominalMemoryGbs * 100.0, kNominalMemoryGbs, best_wgs);
    std::printf("   [roofline.h candidate] sustained_read_gbs = %.2f | witness=%08x:%08x:%08x:%08x\n",
                best_med_gbs, witness_check.x(), witness_check.y(), witness_check.z(),
                witness_check.w());
}

// ---------------------------------------------------------------------------
// Section 3: Register-Resident BF16->FP32 XMX joint_matrix Peak Throughput
// ---------------------------------------------------------------------------

struct XmxPeakBf16Kernel;

void run_xmx_peak_bf16(sycl::queue& q, const DeviceProbeInfo& probe, const Options& opt) {
    std::printf("\n========================================================================\n");
    std::printf("SECTION 3: BF16->FP32 XMX joint_matrix Peak Throughput (8x16x16, SG16)\n");
    std::printf("========================================================================\n");

    if (!probe.supports_sg16) {
        std::printf("SKIP: Device does not report sub-group size 16.\n");
        return;
    }
    if (!probe.supports_bf16_xmx_8x16x16) {
        std::printf("NOTE: matrix_combinations did not list 8x16x16 BF16->FP32; attempting launch anyway.\n");
    }

    // Small bounded inputs preventing FP32 overflow/underflow across inner_iters.
    std::vector<std::uint16_t> h_a(2 * 8 * 16);
    std::vector<std::uint16_t> h_b(2 * 16 * 16);
    for (std::size_t i = 0; i < h_a.size(); ++i) {
        const float v = ((i & 1u) ? -0.125f : 0.125f) * (1.0f + 0.01f * static_cast<float>(i % 7));
        h_a[i]        = f32_to_bf16_bits(v);
    }
    for (std::size_t i = 0; i < h_b.size(); ++i) {
        const float v = ((i & 2u) ? -0.125f : 0.125f) * (1.0f + 0.01f * static_cast<float>(i % 5));
        h_b[i]        = f32_to_bf16_bits(v);
    }

    DeviceBuf<bf16> d_a(q, h_a.size());
    DeviceBuf<bf16> d_b(q, h_b.size());
    q.memcpy(d_a.data(), h_a.data(), d_a.bytes()).wait_and_throw();
    q.memcpy(d_b.data(), h_b.data(), d_b.bytes()).wait_and_throw();

    // 4 independent 8x16x16 accumulators x 4 unrolled steps = 16 DPAS ops per loop iteration.
    // 1024 iterations => 16,384 DPAS ops/SG => 67,108,864 FLOPs/SG.
    constexpr int kInnerIters             = 1024;
    constexpr double kFlopsPerDpas        = 2.0 * 8.0 * 16.0 * 16.0; // 4096 FLOPs
    constexpr double kFlopsPerSg          = static_cast<double>(kInnerIters) * 16.0 * kFlopsPerDpas;
    const std::size_t sgs_per_wg_list[]   = {8, 16};
    const std::size_t wgs_per_core_list[] = {1, 2, 4, 8, 16, 32};

    std::printf("%-10s %-14s %10s %10s %10s %10s %10s\n",
                "SGs/WG", "WGs (perCore)", "med ms", "med TF/s", "min TF/s", "max TF/s", "timer");
    std::printf("--------------------------------------------------------------------------------\n");

    double best_med_tflops = 0.0;
    std::size_t best_wgs   = 0;
    std::size_t best_sgs   = 0;
    float witness_c0       = 0.0f;

    for (std::size_t sgs_per_wg : sgs_per_wg_list) {
        const std::size_t wg_threads = sgs_per_wg * kSubGroupSize;
        for (std::size_t wgs_per_core : wgs_per_core_list) {
            const std::size_t num_wgs   = probe.xe_cores_est * wgs_per_core;
            const std::size_t total_sgs = num_wgs * sgs_per_wg;
            // 1 scalar witness per WG reducing ALL 4 accumulators of ALL SGs (prevents DCE).
            DeviceBuf<float> d_out(q, num_wgs);

            bf16* a_ptr    = d_a.data();
            bf16* b_ptr    = d_b.data();
            float* out_ptr = d_out.data();
            const int iters_arg = kInnerIters;

            try {
                const TimingStats st = benchmark_kernel(q, opt.warmup, opt.iters, [&]() {
                    return q.submit([&](sycl::handler& cgh) {
                        sycl::local_accessor<float, 1> smem(sycl::range<1>{sgs_per_wg * 128}, cgh);
                        cgh.parallel_for<XmxPeakBf16Kernel>(
                            sycl::nd_range<1>{num_wgs * wg_threads, wg_threads},
                            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                                auto wg = it.get_group();
                                auto sg = it.get_sub_group();
                                auto pA = sycl::address_space_cast<
                                    sycl::access::address_space::global_space,
                                    sycl::access::decorated::no>(a_ptr);
                                auto pB = sycl::address_space_cast<
                                    sycl::access::address_space::global_space,
                                    sycl::access::decorated::no>(b_ptr);

                                sycl_matrix::joint_matrix<sycl::sub_group, bf16,
                                                          sycl_matrix::use::a, 8, 16,
                                                          sycl_matrix::layout::row_major>
                                    a0, a1;
                                sycl_matrix::joint_matrix<sycl::sub_group, bf16,
                                                          sycl_matrix::use::b, 16, 16,
                                                          sycl_matrix::layout::row_major>
                                    b0, b1;
                                sycl_matrix::joint_matrix<sycl::sub_group, float,
                                                          sycl_matrix::use::accumulator, 8, 16>
                                    c00, c01, c10, c11;

                                sycl_matrix::joint_matrix_load(sg, a0, pA, 16);
                                sycl_matrix::joint_matrix_load(sg, a1, pA + 8 * 16, 16);
                                sycl_matrix::joint_matrix_load(sg, b0, pB, 16);
                                sycl_matrix::joint_matrix_load(sg, b1, pB + 16 * 16, 16);

                                sycl_matrix::joint_matrix_fill(sg, c00, 0.0f);
                                sycl_matrix::joint_matrix_fill(sg, c01, 0.0f);
                                sycl_matrix::joint_matrix_fill(sg, c10, 0.0f);
                                sycl_matrix::joint_matrix_fill(sg, c11, 0.0f);

                                for (int iter = 0; iter < iters_arg; ++iter) {
                                    // 4x unrolled 2x2 register tile (16 DPAS ops / iter)
                                    sycl_matrix::joint_matrix_mad(sg, c00, a0, b0, c00);
                                    sycl_matrix::joint_matrix_mad(sg, c01, a0, b1, c01);
                                    sycl_matrix::joint_matrix_mad(sg, c10, a1, b0, c10);
                                    sycl_matrix::joint_matrix_mad(sg, c11, a1, b1, c11);

                                    sycl_matrix::joint_matrix_mad(sg, c00, a1, b1, c00);
                                    sycl_matrix::joint_matrix_mad(sg, c01, a1, b0, c01);
                                    sycl_matrix::joint_matrix_mad(sg, c10, a0, b1, c10);
                                    sycl_matrix::joint_matrix_mad(sg, c11, a0, b0, c11);

                                    sycl_matrix::joint_matrix_mad(sg, c00, a0, b0, c00);
                                    sycl_matrix::joint_matrix_mad(sg, c01, a0, b1, c01);
                                    sycl_matrix::joint_matrix_mad(sg, c10, a1, b0, c10);
                                    sycl_matrix::joint_matrix_mad(sg, c11, a1, b1, c11);

                                    sycl_matrix::joint_matrix_mad(sg, c00, a1, b1, c00);
                                    sycl_matrix::joint_matrix_mad(sg, c01, a1, b0, c01);
                                    sycl_matrix::joint_matrix_mad(sg, c10, a0, b1, c10);
                                    sycl_matrix::joint_matrix_mad(sg, c11, a0, b0, c11);
                                }

                                // Reduce all 4 accumulators of EVERY SG into 1 witness per WG
                                // so dead-code elimination cannot prune any accumulator or SG.
                                const std::size_t sg_id   = sg.get_group_linear_id();
                                const std::size_t lane_id = sg.get_local_linear_id();
                                const std::size_t sg_base = sg_id * 128;
                                auto smem_sg_ptr =
                                    smem.get_multi_ptr<sycl::access::decorated::no>() + sg_base;

                                float lane_sum = 0.0f;
                                const auto fold_accum = [&](const auto& acc_mat) {
                                    sycl_matrix::joint_matrix_store(
                                        sg, acc_mat, smem_sg_ptr, 16,
                                        sycl_matrix::layout::row_major);
                                    sycl::group_barrier(sg);
#pragma unroll
                                    for (std::size_t r = 0; r < 8; ++r) {
                                        lane_sum += smem[sg_base + r * 16 + lane_id];
                                    }
                                    sycl::group_barrier(sg);
                                };
                                fold_accum(c00);
                                fold_accum(c01);
                                fold_accum(c10);
                                fold_accum(c11);

                                const float sg_sum =
                                    sycl::reduce_over_group(sg, lane_sum, sycl::plus<float>());
                                sycl::group_barrier(wg);
                                if (sg.leader()) {
                                    smem[sg_id] = sg_sum;
                                }
                                sycl::group_barrier(wg);
                                if (it.get_local_linear_id() == 0) {
                                    float wg_sum = 0.0f;
                                    for (std::size_t s = 0; s < sgs_per_wg; ++s) {
                                        wg_sum += smem[s];
                                    }
                                    out_ptr[it.get_group_linear_id()] = wg_sum;
                                }
                            });
                    });
                });

                const double total_flops = static_cast<double>(total_sgs) * kFlopsPerSg;
                // FLOPs / (ns * 1e3) == TFLOPS (1e12 FLOPs/s = 1e3 FLOPs/ns).
                const double med_tflops = total_flops / (st.median_ns * 1e3);
                const double min_tflops = total_flops / (st.max_ns * 1e3);
                const double max_tflops = total_flops / (st.min_ns * 1e3);

                char wg_label[32];
                std::snprintf(wg_label, sizeof(wg_label), "%zu (%zux)", num_wgs, wgs_per_core);
                std::printf("%-10zu %-14s %10.3f %10.2f %10.2f %10.2f %10s\n", sgs_per_wg,
                            wg_label, st.median_ns * 1e-6, med_tflops, min_tflops, max_tflops,
                            st.used_gpu_events ? "gpu_event" : "host_clk");

                if (med_tflops > best_med_tflops) {
                    best_med_tflops = med_tflops;
                    best_wgs        = num_wgs;
                    best_sgs        = sgs_per_wg;
                    q.memcpy(&witness_c0, d_out.data(), sizeof(float)).wait_and_throw();
                }
            } catch (const sycl::exception& e) {
                std::printf("XMX kernel failed (%s); aborting Section 3 sweep.\n", e.what());
                return;
            }
        }
    }

    std::printf("=> Peak BF16->FP32 XMX Throughput (median): %.2f TFLOPS @ %zu WGs x %zu SGs/WG\n",
                best_med_tflops, best_wgs, best_sgs);
    std::printf("   [roofline.h candidate] bf16_f32_tflops = %.2f | witness_c0=%.6f\n",
                best_med_tflops, static_cast<double>(witness_c0));
}

// ---------------------------------------------------------------------------
// Section 3b: INT8->INT32 XMX joint_matrix Peak Throughput (8x16x32, SG16)
// ---------------------------------------------------------------------------

struct XmxPeakInt8Kernel;

void run_xmx_peak_int8(sycl::queue& q, const DeviceProbeInfo& probe, const Options& opt) {
    std::printf("\n========================================================================\n");
    std::printf("SECTION 3b: INT8->INT32 XMX joint_matrix Peak Throughput (8x16x32, SG16)\n");
    std::printf("========================================================================\n");

    if (!probe.supports_sg16 || !probe.supports_int8_xmx_8x16x32) {
        std::printf("SKIP: Device does not advertise SG16 INT8 8x16x32 joint_matrix support.\n");
        return;
    }

    std::vector<std::int8_t> h_a(16 * 32);
    std::vector<std::int8_t> h_b(32 * 32);
    for (std::size_t i = 0; i < h_a.size(); ++i) {
        h_a[i] = static_cast<std::int8_t>(static_cast<int>(i % 5u) + 1);
    }
    for (std::size_t i = 0; i < h_b.size(); ++i) {
        h_b[i] = static_cast<std::int8_t>(static_cast<int>(i % 3u) + 1);
    }
    DeviceBuf<std::int8_t> d_a(q, h_a.size());
    DeviceBuf<std::int8_t> d_b(q, h_b.size());
    q.memcpy(d_a.data(), h_a.data(), d_a.bytes()).wait_and_throw();
    q.memcpy(d_b.data(), h_b.data(), d_b.bytes()).wait_and_throw();

    // 4 independent 8x16x32 accumulators x 4 unrolled steps = 16 DPAS ops per loop iteration.
    constexpr int kInnerIters             = 1024;
    constexpr double kOpsPerDpas          = 2.0 * 8.0 * 16.0 * 32.0; // 8192 INT8 ops
    constexpr double kOpsPerSg            = static_cast<double>(kInnerIters) * 16.0 * kOpsPerDpas;
    constexpr double kNominalInt8Tops     = 367.0; // 32 Xe2-Cores * 8 XMX * 512 ops/cyc * 2.8 GHz
    const std::size_t sgs_per_wg_list[]   = {8, 16};
    const std::size_t wgs_per_core_list[] = {1, 2, 4, 8, 16, 32};

    std::printf("%-10s %-14s %10s %10s %10s %10s %8s %10s\n",
                "SGs/WG", "WGs (perCore)", "med ms", "med TOPS", "min TOPS", "max TOPS", "%367",
                "timer");
    std::printf("-----------------------------------------------------------------------------------------\n");

    double best_med_tops     = 0.0;
    std::size_t best_wgs     = 0;
    std::size_t best_sgs     = 0;
    std::int64_t witness_c0  = 0;

    for (std::size_t sgs_per_wg : sgs_per_wg_list) {
        const std::size_t wg_threads = sgs_per_wg * kSubGroupSize;
        for (std::size_t wgs_per_core : wgs_per_core_list) {
            const std::size_t num_wgs   = probe.xe_cores_est * wgs_per_core;
            const std::size_t total_sgs = num_wgs * sgs_per_wg;
            DeviceBuf<std::int64_t> d_out(q, num_wgs);

            std::int8_t* a_ptr    = d_a.data();
            std::int8_t* b_ptr    = d_b.data();
            std::int64_t* out_ptr = d_out.data();
            const int iters_arg   = kInnerIters;

            try {
                const TimingStats st = benchmark_kernel(q, opt.warmup, opt.iters, [&]() {
                    return q.submit([&](sycl::handler& cgh) {
                        sycl::local_accessor<std::int32_t, 1> smem(
                            sycl::range<1>{sgs_per_wg * 128}, cgh);
                        cgh.parallel_for<XmxPeakInt8Kernel>(
                            sycl::nd_range<1>{num_wgs * wg_threads, wg_threads},
                            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                                auto wg = it.get_group();
                                auto sg = it.get_sub_group();
                                auto pA = sycl::address_space_cast<
                                    sycl::access::address_space::global_space,
                                    sycl::access::decorated::no>(a_ptr);
                                auto pB = sycl::address_space_cast<
                                    sycl::access::address_space::global_space,
                                    sycl::access::decorated::no>(b_ptr);

                                sycl_matrix::joint_matrix<sycl::sub_group, std::int8_t,
                                                          sycl_matrix::use::a, 8, 32,
                                                          sycl_matrix::layout::row_major>
                                    a0, a1;
                                sycl_matrix::joint_matrix<sycl::sub_group, std::int8_t,
                                                          sycl_matrix::use::b, 32, 16,
                                                          sycl_matrix::layout::row_major>
                                    b0, b1;
                                sycl_matrix::joint_matrix<sycl::sub_group, std::int32_t,
                                                          sycl_matrix::use::accumulator, 8, 16>
                                    c00, c01, c10, c11;

                                sycl_matrix::joint_matrix_load(sg, a0, pA, 32);
                                sycl_matrix::joint_matrix_load(sg, a1, pA + 8 * 32, 32);
                                sycl_matrix::joint_matrix_load(sg, b0, pB, 16);
                                sycl_matrix::joint_matrix_load(sg, b1, pB + 32 * 16, 16);

                                sycl_matrix::joint_matrix_fill(sg, c00, 0);
                                sycl_matrix::joint_matrix_fill(sg, c01, 0);
                                sycl_matrix::joint_matrix_fill(sg, c10, 0);
                                sycl_matrix::joint_matrix_fill(sg, c11, 0);

                                for (int iter = 0; iter < iters_arg; ++iter) {
                                    sycl_matrix::joint_matrix_mad(sg, c00, a0, b0, c00);
                                    sycl_matrix::joint_matrix_mad(sg, c01, a0, b1, c01);
                                    sycl_matrix::joint_matrix_mad(sg, c10, a1, b0, c10);
                                    sycl_matrix::joint_matrix_mad(sg, c11, a1, b1, c11);

                                    sycl_matrix::joint_matrix_mad(sg, c00, a1, b1, c00);
                                    sycl_matrix::joint_matrix_mad(sg, c01, a1, b0, c01);
                                    sycl_matrix::joint_matrix_mad(sg, c10, a0, b1, c10);
                                    sycl_matrix::joint_matrix_mad(sg, c11, a0, b0, c11);

                                    sycl_matrix::joint_matrix_mad(sg, c00, a0, b0, c00);
                                    sycl_matrix::joint_matrix_mad(sg, c01, a0, b1, c01);
                                    sycl_matrix::joint_matrix_mad(sg, c10, a1, b0, c10);
                                    sycl_matrix::joint_matrix_mad(sg, c11, a1, b1, c11);

                                    sycl_matrix::joint_matrix_mad(sg, c00, a1, b1, c00);
                                    sycl_matrix::joint_matrix_mad(sg, c01, a1, b0, c01);
                                    sycl_matrix::joint_matrix_mad(sg, c10, a0, b1, c10);
                                    sycl_matrix::joint_matrix_mad(sg, c11, a0, b0, c11);
                                }

                                const std::size_t sg_id   = sg.get_group_linear_id();
                                const std::size_t lane_id = sg.get_local_linear_id();
                                const std::size_t sg_base = sg_id * 128;
                                auto smem_sg_ptr =
                                    smem.get_multi_ptr<sycl::access::decorated::no>() + sg_base;

                                std::int32_t lane_sum = 0;
                                const auto fold_accum = [&](const auto& acc_mat) {
                                    sycl_matrix::joint_matrix_store(
                                        sg, acc_mat, smem_sg_ptr, 16,
                                        sycl_matrix::layout::row_major);
                                    sycl::group_barrier(sg);
#pragma unroll
                                    for (std::size_t r = 0; r < 8; ++r) {
                                        lane_sum += smem[sg_base + r * 16 + lane_id];
                                    }
                                    sycl::group_barrier(sg);
                                };
                                fold_accum(c00);
                                fold_accum(c01);
                                fold_accum(c10);
                                fold_accum(c11);

                                const std::int32_t sg_sum =
                                    sycl::reduce_over_group(sg, lane_sum, sycl::plus<std::int32_t>());
                                sycl::group_barrier(wg);
                                if (sg.leader()) smem[sg_id] = sg_sum;
                                sycl::group_barrier(wg);
                                if (it.get_local_linear_id() == 0) {
                                    std::int64_t wg_sum = 0;
                                    for (std::size_t s = 0; s < sgs_per_wg; ++s) {
                                        wg_sum += static_cast<std::int64_t>(smem[s]);
                                    }
                                    out_ptr[it.get_group_linear_id()] = wg_sum;
                                }
                            });
                    });
                });

                const double total_ops = static_cast<double>(total_sgs) * kOpsPerSg;
                const double med_tops  = total_ops / (st.median_ns * 1e3);
                const double min_tops  = total_ops / (st.max_ns * 1e3);
                const double max_tops  = total_ops / (st.min_ns * 1e3);

                char wg_label[32];
                std::snprintf(wg_label, sizeof(wg_label), "%zu (%zux)", num_wgs, wgs_per_core);
                std::printf("%-10zu %-14s %10.3f %10.2f %10.2f %10.2f %7.1f%% %10s\n", sgs_per_wg,
                            wg_label, st.median_ns * 1e-6, med_tops, min_tops, max_tops,
                            100.0 * med_tops / kNominalInt8Tops,
                            st.used_gpu_events ? "gpu_event" : "host_clk");

                if (med_tops > best_med_tops) {
                    best_med_tops = med_tops;
                    best_wgs      = num_wgs;
                    best_sgs      = sgs_per_wg;
                    q.memcpy(&witness_c0, d_out.data(), sizeof(std::int64_t)).wait_and_throw();
                }
            } catch (const sycl::exception& e) {
                std::printf("INT8 XMX kernel failed (%s); aborting Section 3b sweep.\n", e.what());
                return;
            }
        }
    }

    std::printf("=> Peak INT8->INT32 XMX Throughput (median): %.2f TOPS (%.1f%% of 367.0) "
                "@ %zu WGs x %zu SGs/WG | witness_c0=%lld\n",
                best_med_tops, 100.0 * best_med_tops / kNominalInt8Tops, best_wgs, best_sgs,
                static_cast<long long>(witness_c0));
}

// ---------------------------------------------------------------------------
// Section 3c: Intel ESIMD Native Integer XMX Probe (s8xs8, mixed s4xs8, s4xs4)
// ---------------------------------------------------------------------------

struct EsimdVerifyS4S8Kernel;
struct EsimdPeakS8S8Kernel;
struct EsimdPeakS4S8Kernel;
struct EsimdPeakS4S4Kernel;

void run_xmx_peak_esimd_int4(sycl::queue& q, const DeviceProbeInfo& probe, const Options& opt) {
    std::printf("\n========================================================================\n");
    std::printf("SECTION 3c: Intel ESIMD Native INT8 / INT4 XMX Probe (BMG-G31 Hardware)\n");
    std::printf("========================================================================\n");

    // 1. Exact 8x32 s4 (Q4_G64 packing) x 32x16 s8 (VNNI) bit-identity verification vs host oracle.
    {
        std::vector<std::uint8_t> h_a(8 * 16);
        std::vector<std::int8_t> h_b(32 * 16);
        std::uint64_t rng = 0x51a7c0deULL;
        for (auto& v : h_a) {
            rng = mix64(rng);
            v   = static_cast<std::uint8_t>(rng & 0xffu);
        }
        for (auto& v : h_b) {
            rng = mix64(rng);
            v   = static_cast<std::int8_t>(static_cast<int>(rng % 251u) - 125);
        }
        std::vector<std::int32_t> ref(128, 0);
        for (int m = 0; m < 8; ++m) {
            for (int n = 0; n < 16; ++n) {
                std::int32_t sum = 0;
                for (int kk = 0; kk < 32; ++kk) {
                    const std::uint8_t byte = h_a[static_cast<std::size_t>(m * 16 + (kk >> 1))];
                    const std::uint32_t nib = (kk & 1) ? static_cast<std::uint32_t>(byte >> 4)
                                                       : static_cast<std::uint32_t>(byte & 0x0fu);
                    const std::int32_t q4   = static_cast<std::int32_t>(nib << 28) >> 28;
                    sum += q4 * static_cast<std::int32_t>(h_b[static_cast<std::size_t>(kk * 16 + n)]);
                }
                ref[static_cast<std::size_t>(m * 16 + n)] = sum;
            }
        }
        DeviceBuf<std::uint8_t> d_a(q, h_a.size());
        DeviceBuf<std::int8_t> d_b(q, h_b.size());
        DeviceBuf<std::int32_t> d_c(q, 128);
        q.memcpy(d_a.data(), h_a.data(), d_a.bytes()).wait_and_throw();
        q.memcpy(d_b.data(), h_b.data(), d_b.bytes()).wait_and_throw();

        const std::uint8_t* a_ptr = d_a.data();
        const std::int8_t* b_ptr  = d_b.data();
        std::int32_t* c_ptr       = d_c.data();
        q.submit([&](sycl::handler& cgh) {
            cgh.parallel_for<EsimdVerifyS4S8Kernel>(
                sycl::nd_range<1>{1, 1}, [=](sycl::nd_item<1>) SYCL_ESIMD_KERNEL {
                    auto a_mat = esimd_lsc::lsc_load_2d<std::uint32_t, 4, 8, 1, false, false>(
                        reinterpret_cast<const std::uint32_t*>(a_ptr), 16 - 1, 8 - 1, 16 - 1, 0, 0);
                    auto b_raw = esimd_lsc::lsc_load_2d<std::int8_t, 16, 32, 1, false, true>(
                        b_ptr, 16 - 1, 32 - 1, 16 - 1, 0, 0);
                    esimd::simd<std::uint32_t, 128> b_mat =
                        b_raw.template bit_cast_view<std::uint32_t>();
                    esimd::simd<std::int32_t, 128> c(0);
                    c = esimd_xmx::dpas<8, 8, std::int32_t, std::int32_t, std::uint32_t,
                                        std::uint32_t, esimd_xmx::dpas_argument_type::s8,
                                        esimd_xmx::dpas_argument_type::s4>(c, b_mat, a_mat);
                    esimd::block_store<std::int32_t, 128>(c_ptr, c);
                });
        }).wait_and_throw();

        std::vector<std::int32_t> obs(128, 0);
        q.memcpy(obs.data(), d_c.data(), d_c.bytes()).wait_and_throw();
        int diffs = 0;
        for (int i = 0; i < 128; ++i) {
            if (obs[static_cast<std::size_t>(i)] != ref[static_cast<std::size_t>(i)]) ++diffs;
        }
        std::printf("  [ESIMD s4(Q4_G64) x s8(VNNI) exact check] %d diffs / 128 [%s]\n", diffs,
                    (diffs == 0) ? "BIT-EXACT PASS" : "FAIL");
        if (diffs != 0) {
            throw std::runtime_error("ESIMD s4 x s8 nibble-order self-test failed");
        }
    }

    // 2. Peak throughput sweep of ESIMD s8xs8 (367 TOPS), mixed s4xs8 (367 TOPS), s4xs4 (734 TOPS).
    const std::size_t num_threads = probe.xe_cores_est * 8u * 16u; // 4096 ESIMD threads on B70
    constexpr int kIters          = 1024;
    DeviceBuf<std::int32_t> d_out(q, num_threads);
    DeviceBuf<std::uint32_t> d_a(q, 128);
    DeviceBuf<std::uint32_t> d_b(q, 256);
    std::vector<std::uint32_t> ha(128, 0x11111111u);
    std::vector<std::uint32_t> hb(256, 0x01010101u);
    q.memcpy(d_a.data(), ha.data(), d_a.bytes()).wait_and_throw();
    q.memcpy(d_b.data(), hb.data(), d_b.bytes()).wait_and_throw();

    const std::uint32_t* a_ptr = d_a.data();
    const std::uint32_t* b_ptr = d_b.data();
    std::int32_t* out_ptr      = d_out.data();
    const int iters_arg        = kIters;

    std::printf("%-26s %10s %10s %10s %10s %12s\n",
                "ESIMD xmx::dpas mode", "med ms", "med TOPS", "nominal", "%nom", "witness");
    std::printf("------------------------------------------------------------------------------------\n");

    // s8 x s8 (8x16x32)
    {
        const TimingStats st = benchmark_kernel(q, opt.warmup, opt.iters, [&]() {
            return q.submit([&](sycl::handler& cgh) {
                cgh.parallel_for<EsimdPeakS8S8Kernel>(
                    sycl::nd_range<1>{num_threads, 8},
                    [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                        esimd::simd<std::uint32_t, 64> a0(a_ptr);
                        esimd::simd<std::uint32_t, 64> a1(a_ptr + 64);
                        esimd::simd<std::uint32_t, 128> b0(b_ptr);
                        esimd::simd<std::uint32_t, 128> b1(b_ptr + 128);
                        esimd::simd<std::int32_t, 128> c0(0), c1(0), c2(0), c3(0);
                        for (int i = 0; i < iters_arg; ++i) {
                            c0 = esimd_xmx::dpas<8, 8, std::int32_t, std::int32_t, std::uint32_t,
                                                 std::uint32_t, esimd_xmx::dpas_argument_type::s8,
                                                 esimd_xmx::dpas_argument_type::s8>(c0, b0, a0);
                            c1 = esimd_xmx::dpas<8, 8, std::int32_t, std::int32_t, std::uint32_t,
                                                 std::uint32_t, esimd_xmx::dpas_argument_type::s8,
                                                 esimd_xmx::dpas_argument_type::s8>(c1, b1, a0);
                            c2 = esimd_xmx::dpas<8, 8, std::int32_t, std::int32_t, std::uint32_t,
                                                 std::uint32_t, esimd_xmx::dpas_argument_type::s8,
                                                 esimd_xmx::dpas_argument_type::s8>(c2, b0, a1);
                            c3 = esimd_xmx::dpas<8, 8, std::int32_t, std::int32_t, std::uint32_t,
                                                 std::uint32_t, esimd_xmx::dpas_argument_type::s8,
                                                 esimd_xmx::dpas_argument_type::s8>(c3, b1, a1);
                        }
                        out_ptr[it.get_global_linear_id()] =
                            esimd::reduce<std::int32_t>(c0 + c1 + c2 + c3, std::plus<>{});
                    });
            });
        });
        const double ops  = static_cast<double>(num_threads) * kIters * 4.0 * (2.0 * 8 * 16 * 32);
        const double tops = ops / (st.median_ns * 1e3);
        std::int32_t w    = 0;
        q.memcpy(&w, d_out.data(), sizeof(w)).wait_and_throw();
        std::printf("%-26s %10.3f %10.2f %10.1f %9.1f%% %12d\n", "s8 x s8 -> s32 (8x16x32)",
                    st.median_ns * 1e-6, tops, 367.0, 100.0 * tops / 367.0, w);
    }

    // s4 x s8 (8x16x32, native mixed W4A8 — zero unpack!)
    {
        const TimingStats st = benchmark_kernel(q, opt.warmup, opt.iters, [&]() {
            return q.submit([&](sycl::handler& cgh) {
                cgh.parallel_for<EsimdPeakS4S8Kernel>(
                    sycl::nd_range<1>{num_threads, 8},
                    [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                        esimd::simd<std::uint32_t, 32> a0(a_ptr);
                        esimd::simd<std::uint32_t, 32> a1(a_ptr + 32);
                        esimd::simd<std::uint32_t, 128> b0(b_ptr);
                        esimd::simd<std::uint32_t, 128> b1(b_ptr + 128);
                        esimd::simd<std::int32_t, 128> c0(0), c1(0), c2(0), c3(0);
                        for (int i = 0; i < iters_arg; ++i) {
                            c0 = esimd_xmx::dpas<8, 8, std::int32_t, std::int32_t, std::uint32_t,
                                                 std::uint32_t, esimd_xmx::dpas_argument_type::s8,
                                                 esimd_xmx::dpas_argument_type::s4>(c0, b0, a0);
                            c1 = esimd_xmx::dpas<8, 8, std::int32_t, std::int32_t, std::uint32_t,
                                                 std::uint32_t, esimd_xmx::dpas_argument_type::s8,
                                                 esimd_xmx::dpas_argument_type::s4>(c1, b1, a0);
                            c2 = esimd_xmx::dpas<8, 8, std::int32_t, std::int32_t, std::uint32_t,
                                                 std::uint32_t, esimd_xmx::dpas_argument_type::s8,
                                                 esimd_xmx::dpas_argument_type::s4>(c2, b0, a1);
                            c3 = esimd_xmx::dpas<8, 8, std::int32_t, std::int32_t, std::uint32_t,
                                                 std::uint32_t, esimd_xmx::dpas_argument_type::s8,
                                                 esimd_xmx::dpas_argument_type::s4>(c3, b1, a1);
                        }
                        out_ptr[it.get_global_linear_id()] =
                            esimd::reduce<std::int32_t>(c0 + c1 + c2 + c3, std::plus<>{});
                    });
            });
        });
        const double ops  = static_cast<double>(num_threads) * kIters * 4.0 * (2.0 * 8 * 16 * 32);
        const double tops = ops / (st.median_ns * 1e3);
        std::int32_t w    = 0;
        q.memcpy(&w, d_out.data(), sizeof(w)).wait_and_throw();
        std::printf("%-26s %10.3f %10.2f %10.1f %9.1f%% %12d\n", "s4 x s8 -> s32 (8x16x32)",
                    st.median_ns * 1e-6, tops, 367.0, 100.0 * tops / 367.0, w);
    }

    // s4 x s4 (8x16x64, native W4A4!)
    {
        const TimingStats st = benchmark_kernel(q, opt.warmup, opt.iters, [&]() {
            return q.submit([&](sycl::handler& cgh) {
                cgh.parallel_for<EsimdPeakS4S4Kernel>(
                    sycl::nd_range<1>{num_threads, 8},
                    [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                        esimd::simd<std::uint32_t, 64> a0(a_ptr);
                        esimd::simd<std::uint32_t, 64> a1(a_ptr + 64);
                        esimd::simd<std::uint32_t, 128> b0(b_ptr);
                        esimd::simd<std::uint32_t, 128> b1(b_ptr + 128);
                        esimd::simd<std::int32_t, 128> c0(0), c1(0), c2(0), c3(0);
                        for (int i = 0; i < iters_arg; ++i) {
                            c0 = esimd_xmx::dpas<8, 8, std::int32_t, std::int32_t, std::uint32_t,
                                                 std::uint32_t, esimd_xmx::dpas_argument_type::s4,
                                                 esimd_xmx::dpas_argument_type::s4>(c0, b0, a0);
                            c1 = esimd_xmx::dpas<8, 8, std::int32_t, std::int32_t, std::uint32_t,
                                                 std::uint32_t, esimd_xmx::dpas_argument_type::s4,
                                                 esimd_xmx::dpas_argument_type::s4>(c1, b1, a0);
                            c2 = esimd_xmx::dpas<8, 8, std::int32_t, std::int32_t, std::uint32_t,
                                                 std::uint32_t, esimd_xmx::dpas_argument_type::s4,
                                                 esimd_xmx::dpas_argument_type::s4>(c2, b0, a1);
                            c3 = esimd_xmx::dpas<8, 8, std::int32_t, std::int32_t, std::uint32_t,
                                                 std::uint32_t, esimd_xmx::dpas_argument_type::s4,
                                                 esimd_xmx::dpas_argument_type::s4>(c3, b1, a1);
                        }
                        out_ptr[it.get_global_linear_id()] =
                            esimd::reduce<std::int32_t>(c0 + c1 + c2 + c3, std::plus<>{});
                    });
            });
        });
        const double ops  = static_cast<double>(num_threads) * kIters * 4.0 * (2.0 * 8 * 16 * 64);
        const double tops = ops / (st.median_ns * 1e3);
        std::int32_t w    = 0;
        q.memcpy(&w, d_out.data(), sizeof(w)).wait_and_throw();
        std::printf("%-26s %10.3f %10.2f %10.1f %9.1f%% %12d\n", "s4 x s4 -> s32 (8x16x64)",
                    st.median_ns * 1e-6, tops, 734.0, 100.0 * tops / 734.0, w);
    }
}

// ---------------------------------------------------------------------------
// Section 4: NVFP4_MUL & BF16 Prototype Kernels
// ---------------------------------------------------------------------------

// Helper: unpack 8 nibbles in a 32-bit word * scale_f32 -> packed 128-bit uint4 (8 BF16s).
// Eliminates D16 scattered SLM writes on Xe2 LSC by emitting a single aligned 16B SLM store.
inline sycl::uint4 dequant_u32_to_bf16x8_u4(std::uint32_t word, float scale) noexcept {
    const float v0 = decode_e2m1_f32((word >> 0) & 0x0fu) * scale;
    const float v1 = decode_e2m1_f32((word >> 4) & 0x0fu) * scale;
    const float v2 = decode_e2m1_f32((word >> 8) & 0x0fu) * scale;
    const float v3 = decode_e2m1_f32((word >> 12) & 0x0fu) * scale;
    const float v4 = decode_e2m1_f32((word >> 16) & 0x0fu) * scale;
    const float v5 = decode_e2m1_f32((word >> 20) & 0x0fu) * scale;
    const float v6 = decode_e2m1_f32((word >> 24) & 0x0fu) * scale;
    const float v7 = decode_e2m1_f32((word >> 28) & 0x0fu) * scale;
    return sycl::uint4(pack_exact_bf16x2(v0, v1), pack_exact_bf16x2(v2, v3),
                       pack_exact_bf16x2(v4, v5), pack_exact_bf16x2(v6, v7));
}

// Helper: reinterpret a 16B-aligned local_accessor<uint4, 1> as a local_space bf16 multi_ptr
// for joint_matrix_load (keeps SLM stores 128-bit aligned and zero-scatter).
inline sycl::multi_ptr<bf16, sycl::access::address_space::local_space, sycl::access::decorated::no>
local_u4_as_bf16_ptr(const sycl::local_accessor<sycl::uint4, 1>& acc) noexcept {
    return sycl::address_space_cast<sycl::access::address_space::local_space,
                                    sycl::access::decorated::no>(
        reinterpret_cast<bf16*>(acc.get_multi_ptr<sycl::access::decorated::no>().get()));
}

// --- Kernel 4a: Pure SIMD16 ALU W4A16 GEMV (T in {1, 4, 8, 16}) ---
// Zero-SLM, zero-WG-barrier design: 8 SGs/WG (128 threads), 2 rows/SG (16 rows/WG).
// Each lane loads 16B (2x uint2 across 2 rows) of nibbles + coalesced uint4 X directly from L1/L2
// (X is <= 213 KiB at T=16, completely resident in BMG-G31's 24 MiB L2).
// Fixed K-order & per-token FMA/SG-reduction guarantees 0-bit col-0 invariance across T.
template <int TUnroll>
struct Nvfp4AluGemvKernel;

template <int TUnroll>
sycl::event launch_nvfp4_alu_gemv(sycl::queue& q, const std::uint8_t* w_codes,
                                  const std::uint8_t* w_scales, float weight_scale,
                                  const std::uint16_t* x, std::uint16_t* out, int n, int k, int t) {
    static constexpr int kSgsPerWg  = 8;
    static constexpr int kWgThreads = kSgsPerWg * kSubGroupSize; // 128
    static constexpr int kRowsPerSg = 2;
    static constexpr int kRowsPerWg = kSgsPerWg * kRowsPerSg;    // 16
    static constexpr int kStepK     = 256;
    const std::size_t num_wgs       = static_cast<std::size_t>(n / kRowsPerWg);

    return q.submit([&](sycl::handler& cgh) {
        cgh.parallel_for<Nvfp4AluGemvKernel<TUnroll>>(
            sycl::nd_range<1>{num_wgs * static_cast<std::size_t>(kWgThreads),
                              static_cast<std::size_t>(kWgThreads)},
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                auto sg         = it.get_sub_group();
                const int tid   = static_cast<int>(it.get_local_linear_id());
                const int sg_id = tid >> 4;
                const int lane  = tid & 15;
                const int row0  = static_cast<int>(it.get_group_linear_id()) * kRowsPerWg +
                                  sg_id * kRowsPerSg;
                const int row1 = row0 + 1;
                const std::size_t row0_code_off =
                    static_cast<std::size_t>(row0) * static_cast<std::size_t>(k / 2);
                const std::size_t row1_code_off =
                    static_cast<std::size_t>(row1) * static_cast<std::size_t>(k / 2);

                float acc0[TUnroll];
                float acc1[TUnroll];
#pragma unroll
                for (int col = 0; col < TUnroll; ++col) {
                    acc0[col] = 0.0f;
                    acc1[col] = 0.0f;
                }

                for (int k0 = 0; k0 < k; k0 += kStepK) {
                    const std::size_t code_off =
                        static_cast<std::size_t>(k0 / 2) + static_cast<std::size_t>(lane * 8);
                    const auto c2_0 = *reinterpret_cast<const sycl::uint2*>(
                        w_codes + row0_code_off + code_off);
                    const auto c2_1 = *reinterpret_cast<const sycl::uint2*>(
                        w_codes + row1_code_off + code_off);

                    std::uint32_t sw0 = 0u;
                    std::uint32_t sw1 = 0u;
                    if (lane < 4) {
                        const int g_base = (k0 / 16) + lane * 4;
                        sw0 = *reinterpret_cast<const std::uint32_t*>(
                            w_scales + nvfp4_scale_byte_offset(row0, g_base, k));
                        sw1 = *reinterpret_cast<const std::uint32_t*>(
                            w_scales + nvfp4_scale_byte_offset(row1, g_base, k));
                    }
                    const std::uint32_t my_sw0 =
                        sycl::select_from_group(sg, sw0, static_cast<std::uint32_t>(lane >> 2));
                    const std::uint32_t my_sw1 =
                        sycl::select_from_group(sg, sw1, static_cast<std::uint32_t>(lane >> 2));
                    const float sf0 = decode_e4m3fn_f32(
                        static_cast<std::uint8_t>((my_sw0 >> ((lane & 3) * 8)) & 0xffu));
                    const float sf1 = decode_e4m3fn_f32(
                        static_cast<std::uint8_t>((my_sw1 >> ((lane & 3) * 8)) & 0xffu));

                    float w0[16], w1[16];
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        w0[j]     = decode_e2m1_f32((c2_0.x() >> (j * 4)) & 0x0fu) * sf0;
                        w0[j + 8] = decode_e2m1_f32((c2_0.y() >> (j * 4)) & 0x0fu) * sf0;
                        w1[j]     = decode_e2m1_f32((c2_1.x() >> (j * 4)) & 0x0fu) * sf1;
                        w1[j + 8] = decode_e2m1_f32((c2_1.y() >> (j * 4)) & 0x0fu) * sf1;
                    }

#pragma unroll
                    for (int col = 0; col < TUnroll; ++col) {
                        if (col < t) {
                            const std::size_t x_off =
                                static_cast<std::size_t>(col) * static_cast<std::size_t>(k) +
                                static_cast<std::size_t>(k0 + lane * 16);
                            const auto xv0 = *reinterpret_cast<const sycl::uint4*>(x + x_off);
                            const auto xv1 = *reinterpret_cast<const sycl::uint4*>(x + x_off + 8);
                            const std::uint32_t xw[8] = {xv0.x(), xv0.y(), xv0.z(), xv0.w(),
                                                         xv1.x(), xv1.y(), xv1.z(), xv1.w()};
                            float d0 = 0.0f;
                            float d1 = 0.0f;
#pragma unroll
                            for (int i = 0; i < 8; ++i) {
                                const float xf0 =
                                    bf16_bits_to_f32(static_cast<std::uint16_t>(xw[i] & 0xffffu));
                                const float xf1 =
                                    bf16_bits_to_f32(static_cast<std::uint16_t>(xw[i] >> 16));
                                d0 = sycl::fma(w0[2 * i + 0], xf0, d0);
                                d0 = sycl::fma(w0[2 * i + 1], xf1, d0);
                                d1 = sycl::fma(w1[2 * i + 0], xf0, d1);
                                d1 = sycl::fma(w1[2 * i + 1], xf1, d1);
                            }
                            acc0[col] += d0;
                            acc1[col] += d1;
                        }
                    }
                }

#pragma unroll
                for (int col = 0; col < TUnroll; ++col) {
                    if (col < t) {
                        const float s0 = sycl::reduce_over_group(sg, acc0[col], sycl::plus<float>());
                        const float s1 = sycl::reduce_over_group(sg, acc1[col], sycl::plus<float>());
                        if (lane == 0) {
                            const std::size_t col_off =
                                static_cast<std::size_t>(col) * static_cast<std::size_t>(n);
                            out[col_off + static_cast<std::size_t>(row0)] =
                                f32_to_bf16_bits(s0 * weight_scale);
                            out[col_off + static_cast<std::size_t>(row1)] =
                                f32_to_bf16_bits(s1 * weight_scale);
                        }
                    }
                }
            });
    });
}

// --- Kernel 4b: SG16 joint_matrix DPAS-GEMV (T in {1, 4, 8, 16}) ---
// 4 SGs/WG (64 threads, 32 output rows/WG). Each SG owns 8 rows x 16 padded token columns:
//   - Double-buffered B_slm[2][16 x 64] stored column-major via 128-bit uint4 SLM stores
//     (zero transpose, zero D16 scatter!), loaded via joint_matrix<use::b, layout::col_major>.
//   - Per-SG A_slm[4][8 x 64] written via 128-bit uint4 SLM stores (4 uint4s/lane, zero D16 scatter).
//   - Identical K=16 DPAS reduction order to Kernel 4c => 0-bit col-0 invariance across ALL T!
struct Nvfp4DpasGemvKernel;

sycl::event launch_nvfp4_dpas_gemv(sycl::queue& q, const std::uint8_t* w_codes,
                                   const std::uint8_t* w_scales, float weight_scale,
                                   const std::uint16_t* x, std::uint16_t* out, int n, int k,
                                   int t) {
    static constexpr int kSgsPerWg  = 4;
    static constexpr int kWgThreads = kSgsPerWg * kSubGroupSize; // 64
    static constexpr int kRowsPerWg = kSgsPerWg * 8;             // 32
    static constexpr int kBk        = 64;
    static constexpr int kBn        = 16;
    static constexpr int kBkVec     = kBk / 8;                   // 8 uint4s per 64 BF16s
    const std::size_t num_wgs       = static_cast<std::size_t>(n / kRowsPerWg);
    const int k_tiles               = k / kBk;

    return q.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<sycl::uint4, 1> b_slm(
            sycl::range<1>{static_cast<std::size_t>(2 * kBn * kBkVec)}, cgh);
        sycl::local_accessor<sycl::uint4, 1> a_slm(
            sycl::range<1>{static_cast<std::size_t>(kSgsPerWg * 8 * kBkVec)}, cgh);
        sycl::local_accessor<float, 1> c_slm(
            sycl::range<1>{static_cast<std::size_t>(kSgsPerWg * 8 * kBn)}, cgh);

        cgh.parallel_for<Nvfp4DpasGemvKernel>(
            sycl::nd_range<1>{num_wgs * static_cast<std::size_t>(kWgThreads),
                              static_cast<std::size_t>(kWgThreads)},
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                auto wg          = it.get_group();
                auto sg          = it.get_sub_group();
                const int tid    = static_cast<int>(it.get_local_linear_id());
                const int sg_id  = tid >> 4;
                const int lane   = tid & 15;
                const int wg_row = static_cast<int>(it.get_group_linear_id()) * kRowsPerWg;
                const int sg_row = wg_row + sg_id * 8;

                auto b_base_ptr = local_u4_as_bf16_ptr(b_slm);
                auto a_sg_ptr   = local_u4_as_bf16_ptr(a_slm) + sg_id * (8 * kBk);
                auto c_sg_ptr   = c_slm.get_multi_ptr<sycl::access::decorated::no>() +
                                  sg_id * (8 * kBn);

                const auto load_b_tile = [&](int kt, int slot) {
                    const int k0             = kt * kBk;
                    const std::size_t b_base = static_cast<std::size_t>(slot * (kBn * kBkVec));
                    for (int task = tid; task < kBn * kBkVec; task += kWgThreads) {
                        const int col  = task >> 3;
                        const int kvec = task & 7;
                        if (col < t) {
                            b_slm[b_base + static_cast<std::size_t>(task)] =
                                *reinterpret_cast<const sycl::uint4*>(
                                    x + static_cast<std::size_t>(col) * static_cast<std::size_t>(k) +
                                    static_cast<std::size_t>(k0 + kvec * 8));
                        } else {
                            b_slm[b_base + static_cast<std::size_t>(task)] = sycl::uint4(0u);
                        }
                    }
                };

                sycl_matrix::joint_matrix<sycl::sub_group, bf16, sycl_matrix::use::a, 8, 16,
                                          sycl_matrix::layout::row_major>
                    sub_a;
                sycl_matrix::joint_matrix<sycl::sub_group, bf16, sycl_matrix::use::b, 16, 16,
                                          sycl_matrix::layout::col_major>
                    sub_b;
                sycl_matrix::joint_matrix<sycl::sub_group, float, sycl_matrix::use::accumulator, 8,
                                          16>
                    sub_c;
                sycl_matrix::joint_matrix_fill(sg, sub_c, 0.0f);

                const int local_r = lane >> 1; // 0..7
                const int half    = lane & 1;  // 0 => k[0..31], 1 => k[32..63]
                const int my_row  = sg_row + local_r;
                const std::size_t my_code_row =
                    static_cast<std::size_t>(my_row) * static_cast<std::size_t>(k / 2);

                load_b_tile(0, 0);
                sycl::group_barrier(wg);

                for (int kt = 0; kt < k_tiles; ++kt) {
                    const int cur = kt & 1;
                    const int nxt = cur ^ 1;
                    const int k0  = kt * kBk;

                    const auto c4 = *reinterpret_cast<const sycl::uint4*>(
                        w_codes + my_code_row + static_cast<std::size_t>(k0 / 2) +
                        static_cast<std::size_t>(half * 16));
                    std::uint32_t sw = 0u;
                    if (half == 0) {
                        sw = *reinterpret_cast<const std::uint32_t*>(
                            w_scales + nvfp4_scale_byte_offset(my_row, k0 / 16, k));
                    }
                    sw = sycl::select_from_group(sg, sw, static_cast<std::uint32_t>(lane & ~1));
                    const float s0 = decode_e4m3fn_f32(
                        static_cast<std::uint8_t>((sw >> (half ? 16 : 0)) & 0xffu));
                    const float s1 = decode_e4m3fn_f32(
                        static_cast<std::uint8_t>((sw >> (half ? 24 : 8)) & 0xffu));

                    const std::size_t a_voff = static_cast<std::size_t>(
                        sg_id * (8 * kBkVec) + local_r * kBkVec + half * 4);
                    a_slm[a_voff + 0] = dequant_u32_to_bf16x8_u4(c4.x(), s0);
                    a_slm[a_voff + 1] = dequant_u32_to_bf16x8_u4(c4.y(), s0);
                    a_slm[a_voff + 2] = dequant_u32_to_bf16x8_u4(c4.z(), s1);
                    a_slm[a_voff + 3] = dequant_u32_to_bf16x8_u4(c4.w(), s1);
                    sycl::group_barrier(sg);

                    if (kt + 1 < k_tiles) {
                        load_b_tile(kt + 1, nxt);
                    }

                    auto b_cur_ptr = b_base_ptr + cur * (kBn * kBk);
#pragma unroll
                    for (int kk = 0; kk < kBk; kk += 16) {
                        sycl_matrix::joint_matrix_load(sg, sub_a, a_sg_ptr + kk, kBk);
                        sycl_matrix::joint_matrix_load(sg, sub_b, b_cur_ptr + kk, kBk);
                        sycl_matrix::joint_matrix_mad(sg, sub_c, sub_a, sub_b, sub_c);
                    }

                    if (kt + 1 < k_tiles) {
                        sycl::group_barrier(wg);
                    }
                }

                sycl_matrix::joint_matrix_store(sg, sub_c, c_sg_ptr, kBn,
                                                sycl_matrix::layout::row_major);
                sycl::group_barrier(sg);

                const int m_out         = lane & 7;
                const int t_start       = lane >> 3;
                const int out_row       = sg_row + m_out;
                const std::size_t c_off = static_cast<std::size_t>(sg_id * (8 * kBn) + m_out * kBn);
                for (int col = t_start; col < t; col += 2) {
                    out[static_cast<std::size_t>(col) * static_cast<std::size_t>(n) +
                        static_cast<std::size_t>(out_row)] =
                        f32_to_bf16_bits(c_slm[c_off + static_cast<std::size_t>(col)] *
                                         weight_scale);
                }
            });
    });
}

// --- Kernel 4c: Double-Buffered 128 KiB SLM Dequant -> BF16 XMX GEMM (T in {16, 64, 256}) ---
// Template instances:
//   - T <= 16: BM=64, BN=16, SG_M=4, SG_N=1 (64 threads, 2x1 tiles/SG, 22 KiB SLM -> 5 WGs/core)
//   - T >  16: BM=64, BN=64, SG_M=4, SG_N=2 (128 threads, 2x2 tiles/SG, 36 KiB SLM -> 3 WGs/core)
// All SLM writes are 128-bit aligned uint4 stores (zero D16 scatter, zero B transpose via
// layout::col_major), software-pipelined with 8x16x16 XMX DPAS using 1 WG barrier per K=64 tile.
template <int Bm, int Bn, int SgM, int SgN>
struct Nvfp4SlmXmxGemmKernel;

template <int Bm, int Bn, int SgM, int SgN>
sycl::event launch_nvfp4_slm_xmx_gemm(sycl::queue& q, const std::uint8_t* w_codes,
                                      const std::uint8_t* w_scales, float weight_scale,
                                      const std::uint16_t* x, std::uint16_t* out, int n, int k,
                                      int t) {
    static constexpr int kBk           = 64;
    static constexpr int kBkVec        = kBk / 8; // 8 uint4s per 64 BF16s
    static constexpr int kNumSgs       = SgM * SgN;
    static constexpr int kWgThreads    = kNumSgs * kSubGroupSize;
    static constexpr int kMt           = (Bm / SgM) / 8;  // 8-row XMX tiles per SG (2)
    static constexpr int kNt           = (Bn / SgN) / 16; // 16-col XMX tiles per SG (1 or 2)
    static constexpr int kATasks       = Bm * 2;          // 128 uint4 code loads per K=64 tile
    static constexpr int kATasksPerThr = kATasks / kWgThreads;
    static constexpr int kBTasks       = Bn * kBkVec;     // uint4 activation loads per K=64 tile
    static constexpr int kBTasksPerThr = kBTasks / kWgThreads;
    static_assert(kATasks % kWgThreads == 0 && kBTasks % kWgThreads == 0);

    const std::size_t grid_m = static_cast<std::size_t>(n / Bm);
    const std::size_t grid_n = static_cast<std::size_t>((t + Bn - 1) / Bn);
    const int k_tiles        = k / kBk;

    return q.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<sycl::uint4, 1> a_slm(
            sycl::range<1>{static_cast<std::size_t>(2 * Bm * kBkVec)}, cgh);
        sycl::local_accessor<sycl::uint4, 1> b_slm(
            sycl::range<1>{static_cast<std::size_t>(2 * Bn * kBkVec)}, cgh);
        sycl::local_accessor<float, 1> c_slm(
            sycl::range<1>{static_cast<std::size_t>(kNumSgs * 8 * 16)}, cgh);

        cgh.parallel_for<Nvfp4SlmXmxGemmKernel<Bm, Bn, SgM, SgN>>(
            sycl::nd_range<2>{
                sycl::range<2>{grid_m * static_cast<std::size_t>(kWgThreads), grid_n},
                sycl::range<2>{static_cast<std::size_t>(kWgThreads), std::size_t{1}}},
            [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
                auto wg         = it.get_group();
                auto sg         = it.get_sub_group();
                const int tid   = static_cast<int>(it.get_local_id(0));
                const int sg_id = tid >> 4;
                const int lane  = tid & 15;
                const int sg_m  = sg_id / SgN;
                const int sg_n  = sg_id % SgN;
                const int m0    = static_cast<int>(it.get_group(0)) * Bm;
                const int n0    = static_cast<int>(it.get_group(1)) * Bn;
                const int sg_m0 = sg_m * (kMt * 8);
                const int sg_n0 = sg_n * (kNt * 16);

                auto a_base_ptr = local_u4_as_bf16_ptr(a_slm);
                auto b_base_ptr = local_u4_as_bf16_ptr(b_slm);
                auto c_sg_ptr   = c_slm.get_multi_ptr<sycl::access::decorated::no>() + sg_id * 128;

                struct PrefetchA {
                    sycl::uint4 c4;
                    std::uint32_t sw;
                    int local_r;
                    int half;
                };
                struct PrefetchB {
                    sycl::uint4 v;
                    int task;
                };

                const auto fetch_a = [&](int kt, PrefetchA (&buf)[kATasksPerThr]) {
                    const int k0 = kt * kBk;
#pragma unroll
                    for (int idx = 0; idx < kATasksPerThr; ++idx) {
                        const int task    = tid + idx * kWgThreads;
                        const int local_r = task >> 1;
                        const int half    = task & 1;
                        const int row     = m0 + local_r;
                        buf[idx].local_r  = local_r;
                        buf[idx].half     = half;
                        buf[idx].c4       = *reinterpret_cast<const sycl::uint4*>(
                            w_codes + static_cast<std::size_t>(row) * static_cast<std::size_t>(k / 2) +
                            static_cast<std::size_t>(k0 / 2 + half * 16));
                        buf[idx].sw = *reinterpret_cast<const std::uint32_t*>(
                            w_scales + nvfp4_scale_byte_offset(row, k0 / 16, k));
                    }
                };

                const auto store_a = [&](int slot, const PrefetchA (&buf)[kATasksPerThr]) {
                    const std::size_t a_vbase = static_cast<std::size_t>(slot * (Bm * kBkVec));
#pragma unroll
                    for (int idx = 0; idx < kATasksPerThr; ++idx) {
                        const int half = buf[idx].half;
                        const float s0 = decode_e4m3fn_f32(
                            static_cast<std::uint8_t>((buf[idx].sw >> (half ? 16 : 0)) & 0xffu));
                        const float s1 = decode_e4m3fn_f32(
                            static_cast<std::uint8_t>((buf[idx].sw >> (half ? 24 : 8)) & 0xffu));
                        const std::size_t dst_voff =
                            a_vbase + static_cast<std::size_t>(buf[idx].local_r * kBkVec + half * 4);
                        a_slm[dst_voff + 0] = dequant_u32_to_bf16x8_u4(buf[idx].c4.x(), s0);
                        a_slm[dst_voff + 1] = dequant_u32_to_bf16x8_u4(buf[idx].c4.y(), s0);
                        a_slm[dst_voff + 2] = dequant_u32_to_bf16x8_u4(buf[idx].c4.z(), s1);
                        a_slm[dst_voff + 3] = dequant_u32_to_bf16x8_u4(buf[idx].c4.w(), s1);
                    }
                };

                const auto fetch_b = [&](int kt, PrefetchB (&buf)[kBTasksPerThr]) {
                    const int k0 = kt * kBk;
#pragma unroll
                    for (int idx = 0; idx < kBTasksPerThr; ++idx) {
                        const int task      = tid + idx * kWgThreads;
                        const int col_local = task >> 3;
                        const int kvec      = task & 7;
                        const int col_g     = n0 + col_local;
                        buf[idx].task       = task;
                        if (col_g < t) {
                            buf[idx].v = *reinterpret_cast<const sycl::uint4*>(
                                x + static_cast<std::size_t>(col_g) * static_cast<std::size_t>(k) +
                                static_cast<std::size_t>(k0 + kvec * 8));
                        } else {
                            buf[idx].v = sycl::uint4(0u);
                        }
                    }
                };

                const auto store_b = [&](int slot, const PrefetchB (&buf)[kBTasksPerThr]) {
                    const std::size_t b_vbase = static_cast<std::size_t>(slot * (Bn * kBkVec));
#pragma unroll
                    for (int idx = 0; idx < kBTasksPerThr; ++idx) {
                        b_slm[b_vbase + static_cast<std::size_t>(buf[idx].task)] = buf[idx].v;
                    }
                };

                sycl_matrix::joint_matrix<sycl::sub_group, bf16, sycl_matrix::use::a, 8, 16,
                                          sycl_matrix::layout::row_major>
                    sub_a[kMt];
                sycl_matrix::joint_matrix<sycl::sub_group, bf16, sycl_matrix::use::b, 16, 16,
                                          sycl_matrix::layout::col_major>
                    sub_b[kNt];
                sycl_matrix::joint_matrix<sycl::sub_group, float, sycl_matrix::use::accumulator, 8,
                                          16>
                    sub_c[kMt][kNt];
#pragma unroll
                for (int mi = 0; mi < kMt; ++mi) {
#pragma unroll
                    for (int ni = 0; ni < kNt; ++ni) {
                        sycl_matrix::joint_matrix_fill(sg, sub_c[mi][ni], 0.0f);
                    }
                }

                {
                    PrefetchA pa[kATasksPerThr];
                    PrefetchB pb[kBTasksPerThr];
                    fetch_a(0, pa);
                    fetch_b(0, pb);
                    store_a(0, pa);
                    store_b(0, pb);
                }
                sycl::group_barrier(wg);

                const auto run_k_substep = [&](int slot, int kk) {
                    auto a_cur = a_base_ptr + slot * (Bm * kBk);
                    auto b_cur = b_base_ptr + slot * (Bn * kBk);
#pragma unroll
                    for (int mi = 0; mi < kMt; ++mi) {
                        sycl_matrix::joint_matrix_load(
                            sg, sub_a[mi], a_cur + (sg_m0 + mi * 8) * kBk + kk, kBk);
                    }
#pragma unroll
                    for (int ni = 0; ni < kNt; ++ni) {
                        sycl_matrix::joint_matrix_load(
                            sg, sub_b[ni], b_cur + (sg_n0 + ni * 16) * kBk + kk, kBk);
                    }
#pragma unroll
                    for (int mi = 0; mi < kMt; ++mi) {
#pragma unroll
                        for (int ni = 0; ni < kNt; ++ni) {
                            sycl_matrix::joint_matrix_mad(sg, sub_c[mi][ni], sub_a[mi], sub_b[ni],
                                                          sub_c[mi][ni]);
                        }
                    }
                };

                for (int kt = 0; kt < k_tiles; ++kt) {
                    const int cur = kt & 1;
                    const int nxt = cur ^ 1;
                    PrefetchA pa_next[kATasksPerThr];
                    PrefetchB pb_next[kBTasksPerThr];

                    if (kt + 1 < k_tiles) {
                        fetch_a(kt + 1, pa_next);
                    }
                    run_k_substep(cur, 0);
                    run_k_substep(cur, 16);

                    if (kt + 1 < k_tiles) {
                        fetch_b(kt + 1, pb_next);
                        store_a(nxt, pa_next);
                    }
                    run_k_substep(cur, 32);
                    run_k_substep(cur, 48);

                    if (kt + 1 < k_tiles) {
                        store_b(nxt, pb_next);
                        sycl::group_barrier(wg);
                    }
                }

                const int m_out         = lane & 7;
                const int t_start       = lane >> 3;
                const std::size_t c_off = static_cast<std::size_t>(sg_id * 128 + m_out * 16);
#pragma unroll
                for (int mi = 0; mi < kMt; ++mi) {
#pragma unroll
                    for (int ni = 0; ni < kNt; ++ni) {
                        sycl_matrix::joint_matrix_store(sg, sub_c[mi][ni], c_sg_ptr, 16,
                                                        sycl_matrix::layout::row_major);
                        sycl::group_barrier(sg);

                        const int out_row = m0 + sg_m0 + mi * 8 + m_out;
                        for (int lt = t_start; lt < 16; lt += 2) {
                            const int out_col = n0 + sg_n0 + ni * 16 + lt;
                            if (out_col < t) {
                                out[static_cast<std::size_t>(out_col) * static_cast<std::size_t>(n) +
                                    static_cast<std::size_t>(out_row)] =
                                    f32_to_bf16_bits(c_slm[c_off + static_cast<std::size_t>(lt)] *
                                                     weight_scale);
                            }
                        }
                        sycl::group_barrier(sg);
                    }
                }
            });
    });
}

// --- BF16 lm_head Kernels (a: SIMD16 ALU GEMV, b: DPAS-GEMV, c: Double-Buffered SLM XMX GEMM) ---

template <int TUnroll>
struct Bf16AluGemvKernel;

template <int TUnroll>
sycl::event launch_bf16_alu_gemv(sycl::queue& q, const bf16* w, const std::uint16_t* x,
                                 std::uint16_t* out, int n, int k, int t) {
    static constexpr int kSgsPerWg  = 8;
    static constexpr int kWgThreads = kSgsPerWg * kSubGroupSize; // 128
    static constexpr int kRowsPerSg = 2;
    static constexpr int kRowsPerWg = kSgsPerWg * kRowsPerSg;    // 16
    static constexpr int kStepK     = 128;                       // 16 lanes * 8 BF16s (16B uint4)
    const std::size_t num_wgs       = static_cast<std::size_t>(n / kRowsPerWg);

    return q.submit([&](sycl::handler& cgh) {
        cgh.parallel_for<Bf16AluGemvKernel<TUnroll>>(
            sycl::nd_range<1>{num_wgs * static_cast<std::size_t>(kWgThreads),
                              static_cast<std::size_t>(kWgThreads)},
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                auto sg         = it.get_sub_group();
                const int tid   = static_cast<int>(it.get_local_linear_id());
                const int sg_id = tid >> 4;
                const int lane  = tid & 15;
                const int row0  = static_cast<int>(it.get_group_linear_id()) * kRowsPerWg +
                                  sg_id * kRowsPerSg;
                const int row1 = row0 + 1;
                const std::size_t row0_off =
                    static_cast<std::size_t>(row0) * static_cast<std::size_t>(k);
                const std::size_t row1_off =
                    static_cast<std::size_t>(row1) * static_cast<std::size_t>(k);

                float acc0[TUnroll];
                float acc1[TUnroll];
#pragma unroll
                for (int col = 0; col < TUnroll; ++col) {
                    acc0[col] = 0.0f;
                    acc1[col] = 0.0f;
                }

                for (int k0 = 0; k0 < k; k0 += kStepK) {
                    const std::size_t k_off = static_cast<std::size_t>(k0 + lane * 8);
                    const auto wv0          = *reinterpret_cast<const sycl::uint4*>(w + row0_off + k_off);
                    const auto wv1          = *reinterpret_cast<const sycl::uint4*>(w + row1_off + k_off);
                    const std::uint32_t ww0[4] = {wv0.x(), wv0.y(), wv0.z(), wv0.w()};
                    const std::uint32_t ww1[4] = {wv1.x(), wv1.y(), wv1.z(), wv1.w()};
                    float wf0[8], wf1[8];
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        wf0[2 * i + 0] = bf16_bits_to_f32(static_cast<std::uint16_t>(ww0[i] & 0xffffu));
                        wf0[2 * i + 1] = bf16_bits_to_f32(static_cast<std::uint16_t>(ww0[i] >> 16));
                        wf1[2 * i + 0] = bf16_bits_to_f32(static_cast<std::uint16_t>(ww1[i] & 0xffffu));
                        wf1[2 * i + 1] = bf16_bits_to_f32(static_cast<std::uint16_t>(ww1[i] >> 16));
                    }

#pragma unroll
                    for (int col = 0; col < TUnroll; ++col) {
                        if (col < t) {
                            const auto xv = *reinterpret_cast<const sycl::uint4*>(
                                x + static_cast<std::size_t>(col) * static_cast<std::size_t>(k) +
                                k_off);
                            const std::uint32_t xw[4] = {xv.x(), xv.y(), xv.z(), xv.w()};
                            float d0 = 0.0f;
                            float d1 = 0.0f;
#pragma unroll
                            for (int i = 0; i < 4; ++i) {
                                const float xf0 =
                                    bf16_bits_to_f32(static_cast<std::uint16_t>(xw[i] & 0xffffu));
                                const float xf1 =
                                    bf16_bits_to_f32(static_cast<std::uint16_t>(xw[i] >> 16));
                                d0 = sycl::fma(wf0[2 * i + 0], xf0, d0);
                                d0 = sycl::fma(wf0[2 * i + 1], xf1, d0);
                                d1 = sycl::fma(wf1[2 * i + 0], xf0, d1);
                                d1 = sycl::fma(wf1[2 * i + 1], xf1, d1);
                            }
                            acc0[col] += d0;
                            acc1[col] += d1;
                        }
                    }
                }

#pragma unroll
                for (int col = 0; col < TUnroll; ++col) {
                    if (col < t) {
                        const float s0 = sycl::reduce_over_group(sg, acc0[col], sycl::plus<float>());
                        const float s1 = sycl::reduce_over_group(sg, acc1[col], sycl::plus<float>());
                        if (lane == 0) {
                            const std::size_t col_off =
                                static_cast<std::size_t>(col) * static_cast<std::size_t>(n);
                            out[col_off + static_cast<std::size_t>(row0)] = f32_to_bf16_bits(s0);
                            out[col_off + static_cast<std::size_t>(row1)] = f32_to_bf16_bits(s1);
                        }
                    }
                }
            });
    });
}

struct Bf16DpasGemvKernel;

sycl::event launch_bf16_dpas_gemv(sycl::queue& q, const bf16* w, const std::uint16_t* x,
                                 std::uint16_t* out, int n, int k, int t) {
    static constexpr int kSgsPerWg  = 4;
    static constexpr int kWgThreads = kSgsPerWg * kSubGroupSize; // 64
    static constexpr int kRowsPerWg = kSgsPerWg * 8;             // 32
    static constexpr int kBk        = 64;
    static constexpr int kBn        = 16;
    static constexpr int kBkVec     = kBk / 8;                   // 8 uint4s per 64 BF16s
    const std::size_t num_wgs       = static_cast<std::size_t>(n / kRowsPerWg);
    const int k_tiles               = k / kBk;
    bf16* w_nc                      = const_cast<bf16*>(w);

    return q.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<sycl::uint4, 1> b_slm(
            sycl::range<1>{static_cast<std::size_t>(2 * kBn * kBkVec)}, cgh);
        sycl::local_accessor<float, 1> c_slm(
            sycl::range<1>{static_cast<std::size_t>(kSgsPerWg * 8 * kBn)}, cgh);

        cgh.parallel_for<Bf16DpasGemvKernel>(
            sycl::nd_range<1>{num_wgs * static_cast<std::size_t>(kWgThreads),
                              static_cast<std::size_t>(kWgThreads)},
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                auto wg          = it.get_group();
                auto sg          = it.get_sub_group();
                const int tid    = static_cast<int>(it.get_local_linear_id());
                const int sg_id  = tid >> 4;
                const int lane   = tid & 15;
                const int sg_row = static_cast<int>(it.get_group_linear_id()) * kRowsPerWg + sg_id * 8;

                auto w_gptr     = sycl::address_space_cast<
                    sycl::access::address_space::global_space,
                    sycl::access::decorated::no>(w_nc);
                auto b_base_ptr = local_u4_as_bf16_ptr(b_slm);
                auto c_sg_ptr   = c_slm.get_multi_ptr<sycl::access::decorated::no>() + sg_id * 128;

                const auto load_b_tile = [&](int kt, int slot) {
                    const int k0             = kt * kBk;
                    const std::size_t b_base = static_cast<std::size_t>(slot * (kBn * kBkVec));
                    for (int task = tid; task < kBn * kBkVec; task += kWgThreads) {
                        const int col  = task >> 3;
                        const int kvec = task & 7;
                        if (col < t) {
                            b_slm[b_base + static_cast<std::size_t>(task)] =
                                *reinterpret_cast<const sycl::uint4*>(
                                    x + static_cast<std::size_t>(col) * static_cast<std::size_t>(k) +
                                    static_cast<std::size_t>(k0 + kvec * 8));
                        } else {
                            b_slm[b_base + static_cast<std::size_t>(task)] = sycl::uint4(0u);
                        }
                    }
                };

                sycl_matrix::joint_matrix<sycl::sub_group, bf16, sycl_matrix::use::a, 8, 16,
                                          sycl_matrix::layout::row_major>
                    sub_a;
                sycl_matrix::joint_matrix<sycl::sub_group, bf16, sycl_matrix::use::b, 16, 16,
                                          sycl_matrix::layout::col_major>
                    sub_b;
                sycl_matrix::joint_matrix<sycl::sub_group, float, sycl_matrix::use::accumulator, 8,
                                          16>
                    sub_c;
                sycl_matrix::joint_matrix_fill(sg, sub_c, 0.0f);

                load_b_tile(0, 0);
                sycl::group_barrier(wg);

                const std::size_t sg_row_elem =
                    static_cast<std::size_t>(sg_row) * static_cast<std::size_t>(k);
                const std::size_t stride_k = static_cast<std::size_t>(k);

                for (int kt = 0; kt < k_tiles; ++kt) {
                    const int cur        = kt & 1;
                    const int nxt        = cur ^ 1;
                    const std::size_t k0 = static_cast<std::size_t>(kt * kBk);

                    if (kt + 1 < k_tiles) {
                        load_b_tile(kt + 1, nxt);
                    }

                    auto b_cur_ptr = b_base_ptr + cur * (kBn * kBk);
#pragma unroll
                    for (int kk = 0; kk < kBk; kk += 16) {
                        sycl_matrix::joint_matrix_load(
                            sg, sub_a, w_gptr + sg_row_elem + k0 + static_cast<std::size_t>(kk),
                            stride_k);
                        sycl_matrix::joint_matrix_load(sg, sub_b, b_cur_ptr + kk, kBk);
                        sycl_matrix::joint_matrix_mad(sg, sub_c, sub_a, sub_b, sub_c);
                    }

                    if (kt + 1 < k_tiles) {
                        sycl::group_barrier(wg);
                    }
                }

                sycl_matrix::joint_matrix_store(sg, sub_c, c_sg_ptr, kBn,
                                                sycl_matrix::layout::row_major);
                sycl::group_barrier(sg);

                const int m_out         = lane & 7;
                const int t_start       = lane >> 3;
                const int out_row       = sg_row + m_out;
                const std::size_t c_off = static_cast<std::size_t>(sg_id * 128 + m_out * kBn);
                for (int col = t_start; col < t; col += 2) {
                    out[static_cast<std::size_t>(col) * static_cast<std::size_t>(n) +
                        static_cast<std::size_t>(out_row)] =
                        f32_to_bf16_bits(c_slm[c_off + static_cast<std::size_t>(col)]);
                }
            });
    });
}

template <int Bm, int Bn, int SgM, int SgN>
struct Bf16SlmXmxGemmKernel;

template <int Bm, int Bn, int SgM, int SgN>
sycl::event launch_bf16_slm_xmx_gemm(sycl::queue& q, const bf16* w, const std::uint16_t* x,
                                     std::uint16_t* out, int n, int k, int t) {
    static constexpr int kBk           = 64;
    static constexpr int kBkVec        = kBk / 8;
    static constexpr int kNumSgs       = SgM * SgN;
    static constexpr int kWgThreads    = kNumSgs * kSubGroupSize;
    static constexpr int kMt           = (Bm / SgM) / 8;
    static constexpr int kNt           = (Bn / SgN) / 16;
    static constexpr int kATasks       = Bm * kBkVec;
    static constexpr int kATasksPerThr = kATasks / kWgThreads;
    static constexpr int kBTasks       = Bn * kBkVec;
    static constexpr int kBTasksPerThr = kBTasks / kWgThreads;
    static_assert(kATasks % kWgThreads == 0 && kBTasks % kWgThreads == 0);

    const std::size_t grid_m = static_cast<std::size_t>(n / Bm);
    const std::size_t grid_n = static_cast<std::size_t>((t + Bn - 1) / Bn);
    const int k_tiles        = k / kBk;

    return q.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<sycl::uint4, 1> a_slm(
            sycl::range<1>{static_cast<std::size_t>(2 * Bm * kBkVec)}, cgh);
        sycl::local_accessor<sycl::uint4, 1> b_slm(
            sycl::range<1>{static_cast<std::size_t>(2 * Bn * kBkVec)}, cgh);
        sycl::local_accessor<float, 1> c_slm(
            sycl::range<1>{static_cast<std::size_t>(kNumSgs * 8 * 16)}, cgh);

        cgh.parallel_for<Bf16SlmXmxGemmKernel<Bm, Bn, SgM, SgN>>(
            sycl::nd_range<2>{
                sycl::range<2>{grid_m * static_cast<std::size_t>(kWgThreads), grid_n},
                sycl::range<2>{static_cast<std::size_t>(kWgThreads), std::size_t{1}}},
            [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
                auto wg         = it.get_group();
                auto sg         = it.get_sub_group();
                const int tid   = static_cast<int>(it.get_local_id(0));
                const int sg_id = tid >> 4;
                const int lane  = tid & 15;
                const int sg_m  = sg_id / SgN;
                const int sg_n  = sg_id % SgN;
                const int m0    = static_cast<int>(it.get_group(0)) * Bm;
                const int n0    = static_cast<int>(it.get_group(1)) * Bn;
                const int sg_m0 = sg_m * (kMt * 8);
                const int sg_n0 = sg_n * (kNt * 16);

                auto a_base_ptr = local_u4_as_bf16_ptr(a_slm);
                auto b_base_ptr = local_u4_as_bf16_ptr(b_slm);
                auto c_sg_ptr   = c_slm.get_multi_ptr<sycl::access::decorated::no>() + sg_id * 128;

                const auto load_a = [&](int kt, int slot) {
                    const int k0              = kt * kBk;
                    const std::size_t a_vbase = static_cast<std::size_t>(slot * (Bm * kBkVec));
#pragma unroll
                    for (int idx = 0; idx < kATasksPerThr; ++idx) {
                        const int task    = tid + idx * kWgThreads;
                        const int local_r = task >> 3;
                        const int kvec    = task & 7;
                        const int row     = m0 + local_r;
                        a_slm[a_vbase + static_cast<std::size_t>(task)] =
                            *reinterpret_cast<const sycl::uint4*>(
                                w + static_cast<std::size_t>(row) * static_cast<std::size_t>(k) +
                                static_cast<std::size_t>(k0 + kvec * 8));
                    }
                };

                const auto load_b = [&](int kt, int slot) {
                    const int k0              = kt * kBk;
                    const std::size_t b_vbase = static_cast<std::size_t>(slot * (Bn * kBkVec));
#pragma unroll
                    for (int idx = 0; idx < kBTasksPerThr; ++idx) {
                        const int task      = tid + idx * kWgThreads;
                        const int col_local = task >> 3;
                        const int kvec      = task & 7;
                        const int col_g     = n0 + col_local;
                        if (col_g < t) {
                            b_slm[b_vbase + static_cast<std::size_t>(task)] =
                                *reinterpret_cast<const sycl::uint4*>(
                                    x + static_cast<std::size_t>(col_g) * static_cast<std::size_t>(k) +
                                    static_cast<std::size_t>(k0 + kvec * 8));
                        } else {
                            b_slm[b_vbase + static_cast<std::size_t>(task)] = sycl::uint4(0u);
                        }
                    }
                };

                sycl_matrix::joint_matrix<sycl::sub_group, bf16, sycl_matrix::use::a, 8, 16,
                                          sycl_matrix::layout::row_major>
                    sub_a[kMt];
                sycl_matrix::joint_matrix<sycl::sub_group, bf16, sycl_matrix::use::b, 16, 16,
                                          sycl_matrix::layout::col_major>
                    sub_b[kNt];
                sycl_matrix::joint_matrix<sycl::sub_group, float, sycl_matrix::use::accumulator, 8,
                                          16>
                    sub_c[kMt][kNt];
#pragma unroll
                for (int mi = 0; mi < kMt; ++mi) {
#pragma unroll
                    for (int ni = 0; ni < kNt; ++ni) {
                        sycl_matrix::joint_matrix_fill(sg, sub_c[mi][ni], 0.0f);
                    }
                }

                load_a(0, 0);
                load_b(0, 0);
                sycl::group_barrier(wg);

                for (int kt = 0; kt < k_tiles; ++kt) {
                    const int cur = kt & 1;
                    const int nxt = cur ^ 1;
                    if (kt + 1 < k_tiles) {
                        load_a(kt + 1, nxt);
                        load_b(kt + 1, nxt);
                    }

                    auto a_cur = a_base_ptr + cur * (Bm * kBk);
                    auto b_cur = b_base_ptr + cur * (Bn * kBk);
#pragma unroll
                    for (int kk = 0; kk < kBk; kk += 16) {
#pragma unroll
                        for (int mi = 0; mi < kMt; ++mi) {
                            sycl_matrix::joint_matrix_load(
                                sg, sub_a[mi], a_cur + (sg_m0 + mi * 8) * kBk + kk, kBk);
                        }
#pragma unroll
                        for (int ni = 0; ni < kNt; ++ni) {
                            sycl_matrix::joint_matrix_load(
                                sg, sub_b[ni], b_cur + (sg_n0 + ni * 16) * kBk + kk, kBk);
                        }
#pragma unroll
                        for (int mi = 0; mi < kMt; ++mi) {
#pragma unroll
                            for (int ni = 0; ni < kNt; ++ni) {
                                sycl_matrix::joint_matrix_mad(sg, sub_c[mi][ni], sub_a[mi],
                                                              sub_b[ni], sub_c[mi][ni]);
                            }
                        }
                    }

                    if (kt + 1 < k_tiles) {
                        sycl::group_barrier(wg);
                    }
                }

                const int m_out         = lane & 7;
                const int t_start       = lane >> 3;
                const std::size_t c_off = static_cast<std::size_t>(sg_id * 128 + m_out * 16);
#pragma unroll
                for (int mi = 0; mi < kMt; ++mi) {
#pragma unroll
                    for (int ni = 0; ni < kNt; ++ni) {
                        sycl_matrix::joint_matrix_store(sg, sub_c[mi][ni], c_sg_ptr, 16,
                                                        sycl_matrix::layout::row_major);
                        sycl::group_barrier(sg);

                        const int out_row = m0 + sg_m0 + mi * 8 + m_out;
                        for (int lt = t_start; lt < 16; lt += 2) {
                            const int out_col = n0 + sg_n0 + ni * 16 + lt;
                            if (out_col < t) {
                                out[static_cast<std::size_t>(out_col) * static_cast<std::size_t>(n) +
                                    static_cast<std::size_t>(out_row)] =
                                    f32_to_bf16_bits(c_slm[c_off + static_cast<std::size_t>(lt)]);
                            }
                        }
                        sycl::group_barrier(sg);
                    }
                }
            });
    });
}

// ---------------------------------------------------------------------------
// Section 4/5 Shared Activation Prep & Direct-Global BF16 XMX GEMM
// ---------------------------------------------------------------------------

inline int padded_t_stride(int t) noexcept {
    // >= 64 and multiple of 64 satisfies Xe2 lsc_load_2d minimum 64B surface pitch.
    return (t <= 64) ? 64 : (((t + 63) / 64) * 64);
}

inline std::uint32_t pack_rne_bf16x2(float a, float b) noexcept {
    return static_cast<std::uint32_t>(f32_to_bf16_bits(a)) |
           (static_cast<std::uint32_t>(f32_to_bf16_bits(b)) << 16);
}

inline sycl::uint4 dequant_s4_u32_to_bf16x8_u4(std::uint32_t word, float scale) noexcept {
    const float v0 = static_cast<float>(static_cast<std::int32_t>(word << 28) >> 28) * scale;
    const float v1 = static_cast<float>(static_cast<std::int32_t>(word << 24) >> 28) * scale;
    const float v2 = static_cast<float>(static_cast<std::int32_t>(word << 20) >> 28) * scale;
    const float v3 = static_cast<float>(static_cast<std::int32_t>(word << 16) >> 28) * scale;
    const float v4 = static_cast<float>(static_cast<std::int32_t>(word << 12) >> 28) * scale;
    const float v5 = static_cast<float>(static_cast<std::int32_t>(word << 8) >> 28) * scale;
    const float v6 = static_cast<float>(static_cast<std::int32_t>(word << 4) >> 28) * scale;
    const float v7 = static_cast<float>(static_cast<std::int32_t>(word) >> 28) * scale;
    return sycl::uint4(pack_rne_bf16x2(v0, v1), pack_rne_bf16x2(v2, v3),
                       pack_rne_bf16x2(v4, v5), pack_rne_bf16x2(v6, v7));
}

inline sycl::uint2 unpack_s4_u32_to_i8x8_u2(std::uint32_t w) noexcept {
    auto sext4 = [](std::uint32_t x) -> std::uint32_t {
        return static_cast<std::uint32_t>(
            static_cast<std::uint8_t>(static_cast<std::int8_t>(static_cast<std::int32_t>(x << 28) >> 28)));
    };
    const std::uint32_t lo = sext4(w) | (sext4(w >> 4) << 8) | (sext4(w >> 8) << 16) |
                             (sext4(w >> 12) << 24);
    const std::uint32_t hi = sext4(w >> 16) | (sext4(w >> 20) << 8) | (sext4(w >> 24) << 16) |
                             (sext4(w >> 28) << 24);
    return sycl::uint2(lo, hi);
}

inline sycl::multi_ptr<std::int8_t, sycl::access::address_space::local_space,
                       sycl::access::decorated::no>
local_u4_as_i8_ptr(const sycl::local_accessor<sycl::uint4, 1>& acc) noexcept {
    return sycl::address_space_cast<sycl::access::address_space::local_space,
                                    sycl::access::decorated::no>(
        reinterpret_cast<std::int8_t*>(acc.get_multi_ptr<sycl::access::decorated::no>().get()));
}

// Transpose column-major BF16 X[K, T] -> row-major BF16 X_rm[K, t_stride] (zero-padded for col>=t).
struct TransposeXColToRowKernel;

sycl::event launch_transpose_x_bf16(sycl::queue& q, const std::uint16_t* x_col, bf16* x_row,
                                    int k, int t, int t_stride) {
    static constexpr std::size_t kWg = 256;
    const std::size_t total          = static_cast<std::size_t>(k) * static_cast<std::size_t>(t_stride);
    const std::size_t grid           = ((total + kWg - 1) / kWg) * kWg;
    return q.submit([&](sycl::handler& cgh) {
        cgh.parallel_for<TransposeXColToRowKernel>(
            sycl::nd_range<1>{grid, kWg}, [=](sycl::nd_item<1> it) {
                const std::size_t idx = it.get_global_linear_id();
                if (idx >= total) return;
                const int kk  = static_cast<int>(idx / static_cast<std::size_t>(t_stride));
                const int col = static_cast<int>(idx % static_cast<std::size_t>(t_stride));
                if (col < t) {
                    x_row[idx] = bf16_from_bits(
                        x_col[static_cast<std::size_t>(col) * static_cast<std::size_t>(k) +
                              static_cast<std::size_t>(kk)]);
                } else {
                    x_row[idx] = bf16_from_bits(0u);
                }
            });
    });
}

// Dynamic per-group symmetric INT8 activation quantization:
// Column-major BF16 X[K, T] -> row-major INT8 X_i8[K, t_stride] + float X_scale[K/GroupSize, t_stride].
// Each column is quantized independently => 0-bit col-0 invariance across ALL T.
template <int GroupSize>
struct QuantXToI8Kernel;

template <int GroupSize>
sycl::event launch_quant_x_bf16_to_i8(sycl::queue& q, const std::uint16_t* x_col, std::int8_t* x_i8,
                                      float* x_scale, int k, int t, int t_stride) {
    static_assert(GroupSize == 32 || GroupSize == 64);
    static constexpr int kSgsPerWg     = 8;
    static constexpr int kWgThreads    = kSgsPerWg * kSubGroupSize; // 128
    static constexpr int kElemsPerLane = GroupSize / kSubGroupSize; // 2 or 4
    const int k_groups                 = k / GroupSize;
    const std::size_t total_sgs        =
        static_cast<std::size_t>(t_stride) * static_cast<std::size_t>(k_groups);
    const std::size_t num_wgs = (total_sgs + static_cast<std::size_t>(kSgsPerWg - 1)) /
                                static_cast<std::size_t>(kSgsPerWg);

    return q.submit([&](sycl::handler& cgh) {
        cgh.parallel_for<QuantXToI8Kernel<GroupSize>>(
            sycl::nd_range<1>{num_wgs * static_cast<std::size_t>(kWgThreads),
                              static_cast<std::size_t>(kWgThreads)},
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                auto sg             = it.get_sub_group();
                const int tid       = static_cast<int>(it.get_local_linear_id());
                const int sg_local  = tid >> 4;
                const int lane      = tid & 15;
                const std::size_t sg_global =
                    it.get_group_linear_id() * static_cast<std::size_t>(kSgsPerWg) +
                    static_cast<std::size_t>(sg_local);
                if (sg_global >= total_sgs) return;

                const int col = static_cast<int>(sg_global % static_cast<std::size_t>(t_stride));
                const int g   = static_cast<int>(sg_global / static_cast<std::size_t>(t_stride));
                const int k0  = g * GroupSize + lane * kElemsPerLane;

                if (col >= t) {
#pragma unroll
                    for (int i = 0; i < kElemsPerLane; ++i) {
                        x_i8[static_cast<std::size_t>(k0 + i) * static_cast<std::size_t>(t_stride) +
                             static_cast<std::size_t>(col)] = 0;
                    }
                    if (lane == 0) {
                        x_scale[static_cast<std::size_t>(g) * static_cast<std::size_t>(t_stride) +
                                static_cast<std::size_t>(col)] = 0.0f;
                    }
                    return;
                }

                float vals[kElemsPerLane];
                float local_max = 0.0f;
                const std::size_t col_base =
                    static_cast<std::size_t>(col) * static_cast<std::size_t>(k);
#pragma unroll
                for (int i = 0; i < kElemsPerLane; ++i) {
                    const float v = bf16_bits_to_f32(x_col[col_base + static_cast<std::size_t>(k0 + i)]);
                    vals[i]       = v;
                    local_max     = sycl::fmax(local_max, sycl::fabs(v));
                }
                const float amax   = sycl::reduce_over_group(sg, local_max, sycl::maximum<float>());
                const float sx     = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
                const float inv_sx = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
#pragma unroll
                for (int i = 0; i < kElemsPerLane; ++i) {
                    const float qf = sycl::clamp(sycl::rint(vals[i] * inv_sx), -127.0f, 127.0f);
                    x_i8[static_cast<std::size_t>(k0 + i) * static_cast<std::size_t>(t_stride) +
                         static_cast<std::size_t>(col)] = static_cast<std::int8_t>(qf);
                }
                if (lane == 0) {
                    x_scale[static_cast<std::size_t>(g) * static_cast<std::size_t>(t_stride) +
                            static_cast<std::size_t>(col)] = sx;
                }
            });
    });
}

// Direct-global 2D-block-load BF16 XMX GEMM (zero SLM, zero WG barriers).
template <int Bm, int Bn, int SgM, int SgN>
struct Bf16DirectXmxGemmKernel;

template <int Bm, int Bn, int SgM, int SgN>
sycl::event launch_bf16_direct_xmx_gemm(sycl::queue& q, const bf16* w, const bf16* x_rm,
                                        std::uint16_t* out, int n, int k, int t, int t_stride) {
    static constexpr int kNumSgs    = SgM * SgN;
    static constexpr int kWgThreads = kNumSgs * kSubGroupSize;
    static constexpr int kMt        = (Bm / SgM) / 8;
    static constexpr int kNt        = (Bn / SgN) / 16;
    const std::size_t grid_m        = static_cast<std::size_t>(n / Bm);
    const std::size_t grid_n        = static_cast<std::size_t>((t + Bn - 1) / Bn);
    bf16* w_nc                      = const_cast<bf16*>(w);
    bf16* x_nc                      = const_cast<bf16*>(x_rm);

    return q.submit([&](sycl::handler& cgh) {
        cgh.parallel_for<Bf16DirectXmxGemmKernel<Bm, Bn, SgM, SgN>>(
            sycl::nd_range<2>{
                sycl::range<2>{grid_m * static_cast<std::size_t>(kWgThreads), grid_n},
                sycl::range<2>{static_cast<std::size_t>(kWgThreads), std::size_t{1}}},
            [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
                auto sg         = it.get_sub_group();
                const int tid   = static_cast<int>(it.get_local_id(0));
                const int sg_id = tid >> 4;
                const int lane  = tid & 15;
                const int m0    = static_cast<int>(it.get_group(0)) * Bm + (sg_id / SgN) * (kMt * 8);
                const int n0    = static_cast<int>(it.get_group(1)) * Bn + (sg_id % SgN) * (kNt * 16);

                auto a_ptr = sycl::address_space_cast<sycl::access::address_space::global_space,
                                                      sycl::access::decorated::no>(w_nc);
                auto b_ptr = sycl::address_space_cast<sycl::access::address_space::global_space,
                                                      sycl::access::decorated::no>(x_nc);

                sycl_matrix::joint_matrix<sycl::sub_group, bf16, sycl_matrix::use::a, 8, 16,
                                          sycl_matrix::layout::row_major>
                    sub_a[kMt];
                sycl_matrix::joint_matrix<sycl::sub_group, bf16, sycl_matrix::use::b, 16, 16,
                                          sycl_matrix::layout::row_major>
                    sub_b[kNt];
                sycl_matrix::joint_matrix<sycl::sub_group, float, sycl_matrix::use::accumulator, 8,
                                          16>
                    sub_c[kMt][kNt];
#pragma unroll
                for (int mi = 0; mi < kMt; ++mi) {
#pragma unroll
                    for (int ni = 0; ni < kNt; ++ni) {
                        sycl_matrix::joint_matrix_fill(sg, sub_c[mi][ni], 0.0f);
                    }
                }

                for (int kk = 0; kk < k; kk += 16) {
#pragma unroll
                    for (int mi = 0; mi < kMt; ++mi) {
                        sycl_matrix::joint_matrix_load(
                            sg, sub_a[mi],
                            a_ptr + static_cast<std::size_t>(m0 + mi * 8) * static_cast<std::size_t>(k) +
                                static_cast<std::size_t>(kk),
                            static_cast<std::size_t>(k));
                    }
#pragma unroll
                    for (int ni = 0; ni < kNt; ++ni) {
                        sycl_matrix::joint_matrix_load(
                            sg, sub_b[ni],
                            b_ptr + static_cast<std::size_t>(kk) * static_cast<std::size_t>(t_stride) +
                                static_cast<std::size_t>(n0 + ni * 16),
                            static_cast<std::size_t>(t_stride));
                    }
#pragma unroll
                    for (int mi = 0; mi < kMt; ++mi) {
#pragma unroll
                        for (int ni = 0; ni < kNt; ++ni) {
                            sycl_matrix::joint_matrix_mad(sg, sub_c[mi][ni], sub_a[mi], sub_b[ni],
                                                          sub_c[mi][ni]);
                        }
                    }
                }

#pragma unroll
                for (int mi = 0; mi < kMt; ++mi) {
#pragma unroll
                    for (int ni = 0; ni < kNt; ++ni) {
                        const int out_col = n0 + ni * 16 + lane;
                        auto wi           = sycl::ext::oneapi::detail::get_wi_data(sg, sub_c[mi][ni]);
                        if (out_col < t) {
                            const std::size_t col_off =
                                static_cast<std::size_t>(out_col) * static_cast<std::size_t>(n);
#pragma unroll
                            for (int r = 0; r < 8; ++r) {
                                out[col_off + static_cast<std::size_t>(m0 + mi * 8 + r)] =
                                    f32_to_bf16_bits(static_cast<float>(wi[r]));
                            }
                        }
                    }
                }
            });
    });
}

// ---------------------------------------------------------------------------
// Section 5: Xe2-Native Integer Format Kernels (Q4_G64, U4Z8_G16, Q8_G32)
// ---------------------------------------------------------------------------

// --- 5a. Q4_G64_FP16 Decode GEMV (T in {1, 4, 8}, coalesced 16B uint4, delayed G64 scale) ---
template <int TUnroll>
struct Q4G64AluGemvKernel;

template <int TUnroll>
sycl::event launch_q4_g64_alu_gemv(sycl::queue& q, const std::uint8_t* w_codes,
                                   const sycl::half* w_scales, const std::uint16_t* x,
                                   std::uint16_t* out, int n, int k, int t) {
    static constexpr int kSgsPerWg  = 8;
    static constexpr int kWgThreads = kSgsPerWg * kSubGroupSize; // 128
    static constexpr int kRowsPerSg = 2;
    static constexpr int kRowsPerWg = kSgsPerWg * kRowsPerSg;    // 16
    const std::size_t num_wgs       = static_cast<std::size_t>(n / kRowsPerWg);
    const int k_groups              = k / 64;

    return q.submit([&](sycl::handler& cgh) {
        cgh.parallel_for<Q4G64AluGemvKernel<TUnroll>>(
            sycl::nd_range<1>{num_wgs * static_cast<std::size_t>(kWgThreads),
                              static_cast<std::size_t>(kWgThreads)},
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                auto sg         = it.get_sub_group();
                const int tid   = static_cast<int>(it.get_local_linear_id());
                const int sg_id = tid >> 4;
                const int lane  = tid & 15;
                const int row0  = static_cast<int>(it.get_group_linear_id()) * kRowsPerWg +
                                  sg_id * kRowsPerSg;
                const int row1 = row0 + 1;
                const std::size_t row0_c =
                    static_cast<std::size_t>(row0) * static_cast<std::size_t>(k / 2);
                const std::size_t row1_c =
                    static_cast<std::size_t>(row1) * static_cast<std::size_t>(k / 2);
                const std::size_t row0_s =
                    static_cast<std::size_t>(row0) * static_cast<std::size_t>(k_groups);
                const std::size_t row1_s =
                    static_cast<std::size_t>(row1) * static_cast<std::size_t>(k_groups);

                float acc0[TUnroll];
                float acc1[TUnroll];
#pragma unroll
                for (int col = 0; col < TUnroll; ++col) {
                    acc0[col] = 0.0f;
                    acc1[col] = 0.0f;
                }

                // Step K by 512 (8 G64 groups, 16 lanes * 16B uint4 = 256B = 4 full cachelines/row).
                for (int k0 = 0; k0 < k; k0 += 512) {
                    const int g_mine        = (k0 >> 6) + (lane >> 1);
                    const std::size_t koff  = static_cast<std::size_t>(k0 >> 1) +
                                              static_cast<std::size_t>(lane * 16);
                    const auto c4_0 = *reinterpret_cast<const sycl::uint4*>(w_codes + row0_c + koff);
                    const auto c4_1 = *reinterpret_cast<const sycl::uint4*>(w_codes + row1_c + koff);
                    const float sc0 = static_cast<float>(w_scales[row0_s + static_cast<std::size_t>(g_mine)]);
                    const float sc1 = static_cast<float>(w_scales[row1_s + static_cast<std::size_t>(g_mine)]);

                    const std::uint32_t cw0[4] = {c4_0.x(), c4_0.y(), c4_0.z(), c4_0.w()};
                    const std::uint32_t cw1[4] = {c4_1.x(), c4_1.y(), c4_1.z(), c4_1.w()};

                    float d0[TUnroll];
                    float d1[TUnroll];
#pragma unroll
                    for (int col = 0; col < TUnroll; ++col) {
                        d0[col] = 0.0f;
                        d1[col] = 0.0f;
                    }

#pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        const std::uint32_t w0 = cw0[p];
                        const std::uint32_t w1 = cw1[p];
                        float q0[8], q1[8];
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const int sh0 = 28 - j * 8;
                            const int sh1 = 24 - j * 8;
                            q0[2 * j + 0] = static_cast<float>(static_cast<std::int32_t>(w0 << sh0) >> 28);
                            q0[2 * j + 1] = static_cast<float>(static_cast<std::int32_t>(w0 << sh1) >> 28);
                            q1[2 * j + 0] = static_cast<float>(static_cast<std::int32_t>(w1 << sh0) >> 28);
                            q1[2 * j + 1] = static_cast<float>(static_cast<std::int32_t>(w1 << sh1) >> 28);
                        }
                        const std::size_t x_koff = static_cast<std::size_t>(k0 + lane * 32 + p * 8);
#pragma unroll
                        for (int col = 0; col < TUnroll; ++col) {
                            if (col < t) {
                                const auto xv = *reinterpret_cast<const sycl::uint4*>(
                                    x + static_cast<std::size_t>(col) * static_cast<std::size_t>(k) +
                                    x_koff);
                                const std::uint32_t xw[4] = {xv.x(), xv.y(), xv.z(), xv.w()};
#pragma unroll
                                for (int j = 0; j < 4; ++j) {
                                    const float xf0 = sycl::bit_cast<float>(xw[j] << 16);
                                    const float xf1 = sycl::bit_cast<float>(xw[j] & 0xffff0000u);
                                    d0[col] = sycl::fma(q0[2 * j + 0], xf0, d0[col]);
                                    d0[col] = sycl::fma(q0[2 * j + 1], xf1, d0[col]);
                                    d1[col] = sycl::fma(q1[2 * j + 0], xf0, d1[col]);
                                    d1[col] = sycl::fma(q1[2 * j + 1], xf1, d1[col]);
                                }
                            }
                        }
                    }

#pragma unroll
                    for (int col = 0; col < TUnroll; ++col) {
                        if (col < t) {
                            acc0[col] = sycl::fma(d0[col], sc0, acc0[col]);
                            acc1[col] = sycl::fma(d1[col], sc1, acc1[col]);
                        }
                    }
                }

#pragma unroll
                for (int col = 0; col < TUnroll; ++col) {
                    if (col < t) {
                        const float s0 = sycl::reduce_over_group(sg, acc0[col], sycl::plus<float>());
                        const float s1 = sycl::reduce_over_group(sg, acc1[col], sycl::plus<float>());
                        if (lane == 0) {
                            const std::size_t col_off =
                                static_cast<std::size_t>(col) * static_cast<std::size_t>(n);
                            out[col_off + static_cast<std::size_t>(row0)] = f32_to_bf16_bits(s0);
                            out[col_off + static_cast<std::size_t>(row1)] = f32_to_bf16_bits(s1);
                        }
                    }
                }
            });
    });
}

// --- 5b. Q4_G64_FP16 W4A16 GEMM (WG-shared double-buffered padded SLM -> BF16 XMX + Direct B) ---
template <int Bm, int Bn, int SgM, int SgN>
struct Q4G64W4A16XmxKernel;

template <int Bm, int Bn, int SgM, int SgN>
sycl::event launch_q4_g64_w4a16_xmx(sycl::queue& q, const std::uint8_t* w_codes,
                                    const sycl::half* w_scales, const bf16* x_rm,
                                    std::uint16_t* out, int n, int k, int t, int t_stride) {
    static constexpr int kNumSgs     = SgM * SgN;
    static constexpr int kWgThreads  = kNumSgs * kSubGroupSize;
    static constexpr int kMt         = (Bm / SgM) / 8;
    static constexpr int kNt         = (Bn / SgN) / 16;
    static constexpr int kStrideBf16 = 72; // 64 + 8 BF16 (+16B pad avoids SLM bank conflicts)
    static constexpr int kStrideVec  = 9;  // 9 uint4s per row
    const std::size_t grid_m         = static_cast<std::size_t>(n / Bm);
    const std::size_t grid_n         = static_cast<std::size_t>((t + Bn - 1) / Bn);
    const int k_groups               = k / 64;
    bf16* x_nc                       = const_cast<bf16*>(x_rm);

    return q.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<sycl::uint4, 1> a_slm(
            sycl::range<1>{static_cast<std::size_t>(2 * Bm * kStrideVec)}, cgh);
        cgh.parallel_for<Q4G64W4A16XmxKernel<Bm, Bn, SgM, SgN>>(
            sycl::nd_range<2>{
                sycl::range<2>{grid_m * static_cast<std::size_t>(kWgThreads), grid_n},
                sycl::range<2>{static_cast<std::size_t>(kWgThreads), std::size_t{1}}},
            [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
                auto wg          = it.get_group();
                auto sg          = it.get_sub_group();
                const int tid    = static_cast<int>(it.get_local_id(0));
                const int sg_id  = tid >> 4;
                const int lane   = tid & 15;
                const int wg_m0  = static_cast<int>(it.get_group(0)) * Bm;
                const int sg_m_o = (sg_id / SgN) * (kMt * 8);
                const int m0     = wg_m0 + sg_m_o;
                const int n0     = static_cast<int>(it.get_group(1)) * Bn + (sg_id % SgN) * (kNt * 16);

                auto a_base = local_u4_as_bf16_ptr(a_slm);
                auto b_ptr  = sycl::address_space_cast<sycl::access::address_space::global_space,
                                                       sycl::access::decorated::no>(x_nc);

                sycl_matrix::joint_matrix<sycl::sub_group, float, sycl_matrix::use::accumulator, 8,
                                          16>
                    sub_c[kMt][kNt];
#pragma unroll
                for (int mi = 0; mi < kMt; ++mi) {
#pragma unroll
                    for (int ni = 0; ni < kNt; ++ni) {
                        sycl_matrix::joint_matrix_fill(sg, sub_c[mi][ni], 0.0f);
                    }
                }

                const auto load_a_slot = [&](int g, int slot) {
                    const std::size_t sbase = static_cast<std::size_t>(slot * Bm * kStrideVec);
                    for (int task = tid; task < Bm * 8; task += kWgThreads) {
                        const int lr   = task >> 3;
                        const int widx = task & 7;
                        const int row  = wg_m0 + lr;
                        const std::uint32_t raw = *reinterpret_cast<const std::uint32_t*>(
                            w_codes + static_cast<std::size_t>(row) * static_cast<std::size_t>(k / 2) +
                            static_cast<std::size_t>(g * 32 + widx * 4));
                        const float sc = static_cast<float>(
                            w_scales[static_cast<std::size_t>(row) * static_cast<std::size_t>(k_groups) +
                                     static_cast<std::size_t>(g)]);
                        a_slm[sbase + static_cast<std::size_t>(lr * kStrideVec + widx)] =
                            dequant_s4_u32_to_bf16x8_u4(raw, sc);
                    }
                };

                load_a_slot(0, 0);
                sycl::group_barrier(wg);

                for (int g = 0; g < k_groups; ++g) {
                    const int cur = g & 1;
                    const int nxt = cur ^ 1;
                    if (g + 1 < k_groups) load_a_slot(g + 1, nxt);

                    const int kk0 = g * 64;
                    auto a_cur    = a_base + cur * (Bm * kStrideBf16);
#pragma unroll
                    for (int sub = 0; sub < 4; ++sub) {
                        sycl_matrix::joint_matrix<sycl::sub_group, bf16, sycl_matrix::use::a, 8, 16,
                                                  sycl_matrix::layout::row_major>
                            sub_a[kMt];
                        sycl_matrix::joint_matrix<sycl::sub_group, bf16, sycl_matrix::use::b, 16, 16,
                                                  sycl_matrix::layout::row_major>
                            sub_b[kNt];
#pragma unroll
                        for (int mi = 0; mi < kMt; ++mi) {
                            sycl_matrix::joint_matrix_load(
                                sg, sub_a[mi],
                                a_cur + (sg_m_o + mi * 8) * kStrideBf16 + sub * 16, kStrideBf16);
                        }
#pragma unroll
                        for (int ni = 0; ni < kNt; ++ni) {
                            sycl_matrix::joint_matrix_load(
                                sg, sub_b[ni],
                                b_ptr +
                                    static_cast<std::size_t>(kk0 + sub * 16) *
                                        static_cast<std::size_t>(t_stride) +
                                    static_cast<std::size_t>(n0 + ni * 16),
                                static_cast<std::size_t>(t_stride));
                        }
#pragma unroll
                        for (int mi = 0; mi < kMt; ++mi) {
#pragma unroll
                            for (int ni = 0; ni < kNt; ++ni) {
                                sycl_matrix::joint_matrix_mad(sg, sub_c[mi][ni], sub_a[mi],
                                                              sub_b[ni], sub_c[mi][ni]);
                            }
                        }
                    }
                    if (g + 1 < k_groups) sycl::group_barrier(wg);
                }

#pragma unroll
                for (int mi = 0; mi < kMt; ++mi) {
#pragma unroll
                    for (int ni = 0; ni < kNt; ++ni) {
                        const int out_col = n0 + ni * 16 + lane;
                        auto wi           = sycl::ext::oneapi::detail::get_wi_data(sg, sub_c[mi][ni]);
                        if (out_col < t) {
                            const std::size_t col_off =
                                static_cast<std::size_t>(out_col) * static_cast<std::size_t>(n);
#pragma unroll
                            for (int r = 0; r < 8; ++r) {
                                out[col_off + static_cast<std::size_t>(m0 + mi * 8 + r)] =
                                    f32_to_bf16_bits(static_cast<float>(wi[r]));
                            }
                        }
                    }
                }
            });
    });
}

// --- 5c. Q4_G64_FP16 W4A8 SYCL joint_matrix GEMM (padded SLM unpack -> 367 TOPS INT8 XMX) ---
template <int Bm, int Bn, int SgM, int SgN>
struct Q4G64W4A8SyclKernel;

template <int Bm, int Bn, int SgM, int SgN>
sycl::event launch_q4_g64_w4a8_sycl(sycl::queue& q, const std::uint8_t* w_codes,
                                    const sycl::half* w_scales, const std::int8_t* x_i8,
                                    const float* x_scale, std::uint16_t* out, int n, int k, int t,
                                    int t_stride) {
    static constexpr int kNumSgs    = SgM * SgN;
    static constexpr int kWgThreads = kNumSgs * kSubGroupSize;
    static constexpr int kMt        = (Bm / SgM) / 8;
    static constexpr int kNt        = (Bn / SgN) / 16;
    static constexpr int kStrideI8  = 80; // 64 + 16B pad avoids SLM bank conflicts
    static constexpr int kStrideVec = 5;  // 5 uint4s per row
    const std::size_t grid_m        = static_cast<std::size_t>(n / Bm);
    const std::size_t grid_n        = static_cast<std::size_t>((t + Bn - 1) / Bn);
    const int k_groups              = k / 64;
    std::int8_t* x_nc               = const_cast<std::int8_t*>(x_i8);

    return q.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<sycl::uint4, 1> a_slm(
            sycl::range<1>{static_cast<std::size_t>(2 * Bm * kStrideVec)}, cgh);
        cgh.parallel_for<Q4G64W4A8SyclKernel<Bm, Bn, SgM, SgN>>(
            sycl::nd_range<2>{
                sycl::range<2>{grid_m * static_cast<std::size_t>(kWgThreads), grid_n},
                sycl::range<2>{static_cast<std::size_t>(kWgThreads), std::size_t{1}}},
            [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
                auto wg          = it.get_group();
                auto sg          = it.get_sub_group();
                const int tid    = static_cast<int>(it.get_local_id(0));
                const int sg_id  = tid >> 4;
                const int lane   = tid & 15;
                const int wg_m0  = static_cast<int>(it.get_group(0)) * Bm;
                const int sg_m_o = (sg_id / SgN) * (kMt * 8);
                const int m0     = wg_m0 + sg_m_o;
                const int n0     = static_cast<int>(it.get_group(1)) * Bn + (sg_id % SgN) * (kNt * 16);

                auto a_base = local_u4_as_i8_ptr(a_slm);
                auto b_ptr  = sycl::address_space_cast<sycl::access::address_space::global_space,
                                                       sycl::access::decorated::no>(x_nc);

                float acc[kMt][kNt][8];
#pragma unroll
                for (int mi = 0; mi < kMt; ++mi) {
#pragma unroll
                    for (int ni = 0; ni < kNt; ++ni) {
#pragma unroll
                        for (int r = 0; r < 8; ++r) acc[mi][ni][r] = 0.0f;
                    }
                }

                const auto load_a_slot = [&](int g, int slot) {
                    const std::size_t sbase = static_cast<std::size_t>(slot * Bm * kStrideVec);
                    for (int task = tid; task < Bm * 4; task += kWgThreads) {
                        const int lr   = task >> 2;
                        const int qch  = task & 3; // 8 bytes (16 nibbles -> 16 int8s = 1 uint4)
                        const auto raw2 = *reinterpret_cast<const sycl::uint2*>(
                            w_codes + static_cast<std::size_t>(wg_m0 + lr) * static_cast<std::size_t>(k / 2) +
                            static_cast<std::size_t>(g * 32 + qch * 8));
                        const auto u0 = unpack_s4_u32_to_i8x8_u2(raw2.x());
                        const auto u1 = unpack_s4_u32_to_i8x8_u2(raw2.y());
                        a_slm[sbase + static_cast<std::size_t>(lr * kStrideVec + qch)] =
                            sycl::uint4(u0.x(), u0.y(), u1.x(), u1.y());
                    }
                };

                load_a_slot(0, 0);
                sycl::group_barrier(wg);

                for (int g = 0; g < k_groups; ++g) {
                    const int cur = g & 1;
                    const int nxt = cur ^ 1;
                    if (g + 1 < k_groups) load_a_slot(g + 1, nxt);

                    const int kk0 = g * 64;
                    auto a_cur    = a_base + cur * (Bm * kStrideI8);
                    sycl_matrix::joint_matrix<sycl::sub_group, std::int8_t, sycl_matrix::use::b, 32,
                                              16, sycl_matrix::layout::row_major>
                        sub_b0[kNt], sub_b1[kNt];
                    float xs[kNt];
#pragma unroll
                    for (int ni = 0; ni < kNt; ++ni) {
                        sycl_matrix::joint_matrix_load(
                            sg, sub_b0[ni],
                            b_ptr +
                                static_cast<std::size_t>(kk0) * static_cast<std::size_t>(t_stride) +
                                static_cast<std::size_t>(n0 + ni * 16),
                            static_cast<std::size_t>(t_stride));
                        sycl_matrix::joint_matrix_load(
                            sg, sub_b1[ni],
                            b_ptr +
                                static_cast<std::size_t>(kk0 + 32) *
                                    static_cast<std::size_t>(t_stride) +
                                static_cast<std::size_t>(n0 + ni * 16),
                            static_cast<std::size_t>(t_stride));
                        xs[ni] = x_scale[static_cast<std::size_t>(g) *
                                             static_cast<std::size_t>(t_stride) +
                                         static_cast<std::size_t>(n0 + ni * 16 + lane)];
                    }

                    const int ws_row = (lane < kMt * 8) ? (m0 + lane) : m0;
                    const float ws_lane = static_cast<float>(
                        w_scales[static_cast<std::size_t>(ws_row) * static_cast<std::size_t>(k_groups) +
                                 static_cast<std::size_t>(g)]);

#pragma unroll
                    for (int mi = 0; mi < kMt; ++mi) {
                        sycl_matrix::joint_matrix<sycl::sub_group, std::int8_t, sycl_matrix::use::a,
                                                  8, 32, sycl_matrix::layout::row_major>
                            a0, a1;
                        sycl_matrix::joint_matrix_load(
                            sg, a0, a_cur + (sg_m_o + mi * 8) * kStrideI8 + 0, kStrideI8);
                        sycl_matrix::joint_matrix_load(
                            sg, a1, a_cur + (sg_m_o + mi * 8) * kStrideI8 + 32, kStrideI8);
#pragma unroll
                        for (int ni = 0; ni < kNt; ++ni) {
                            sycl_matrix::joint_matrix<sycl::sub_group, std::int32_t,
                                                      sycl_matrix::use::accumulator, 8, 16>
                                tmp_c;
                            sycl_matrix::joint_matrix_fill(sg, tmp_c, 0);
                            sycl_matrix::joint_matrix_mad(sg, tmp_c, a0, sub_b0[ni], tmp_c);
                            sycl_matrix::joint_matrix_mad(sg, tmp_c, a1, sub_b1[ni], tmp_c);
                            auto wi = sycl::ext::oneapi::detail::get_wi_data(sg, tmp_c);
#pragma unroll
                            for (int r = 0; r < 8; ++r) {
                                const float ws_r = sycl::select_from_group(
                                    sg, ws_lane, static_cast<std::uint32_t>(mi * 8 + r));
                                acc[mi][ni][r] = sycl::fma(
                                    static_cast<float>(static_cast<std::int32_t>(wi[r])),
                                    ws_r * xs[ni], acc[mi][ni][r]);
                            }
                        }
                    }
                    if (g + 1 < k_groups) sycl::group_barrier(wg);
                }

#pragma unroll
                for (int mi = 0; mi < kMt; ++mi) {
#pragma unroll
                    for (int ni = 0; ni < kNt; ++ni) {
                        const int out_col = n0 + ni * 16 + lane;
                        if (out_col < t) {
                            const std::size_t col_off =
                                static_cast<std::size_t>(out_col) * static_cast<std::size_t>(n);
#pragma unroll
                            for (int r = 0; r < 8; ++r) {
                                out[col_off + static_cast<std::size_t>(m0 + mi * 8 + r)] =
                                    f32_to_bf16_bits(acc[mi][ni][r]);
                            }
                        }
                    }
                }
            });
    });
}

// --- 5d. Q4_G64_FP16 W4A8 Intel ESIMD Native s4 x s8 XMX GEMM (ZERO unpack, ZERO SLM, ZERO spill) ---
template <int TgM, int TgN, int Mt, int Nt>
struct Q4G64W4A8EsimdKernel;

template <int TgM, int TgN, int Mt, int Nt>
sycl::event launch_q4_g64_w4a8_esimd(sycl::queue& q, const std::uint8_t* w_codes,
                                     const sycl::half* w_scales, const std::int8_t* x_i8,
                                     const float* x_scale, std::uint16_t* out, int n, int k, int t,
                                     int t_stride) {
    static constexpr int kBm = TgM * Mt * 8;
    static constexpr int kBn = TgN * Nt * 16;
    const std::size_t grid_m = static_cast<std::size_t>(n / kBm);
    const std::size_t grid_n = static_cast<std::size_t>((t + kBn - 1) / kBn);

    return q.submit([&](sycl::handler& cgh) {
        cgh.parallel_for<Q4G64W4A8EsimdKernel<TgM, TgN, Mt, Nt>>(
            sycl::nd_range<2>{
                sycl::range<2>{grid_m * static_cast<std::size_t>(TgM),
                               grid_n * static_cast<std::size_t>(TgN)},
                sycl::range<2>{static_cast<std::size_t>(TgM), static_cast<std::size_t>(TgN)}},
            [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
                const int m0                = static_cast<int>(it.get_global_id(0)) * (Mt * 8);
                const int n0                = static_cast<int>(it.get_global_id(1)) * (Nt * 16);
                const int k_groups          = k / 64;
                const std::uint32_t a_pitch = static_cast<std::uint32_t>(k / 2);
                const std::uint32_t b_pitch = static_cast<std::uint32_t>(t_stride);

                esimd::simd<float, 128> acc[Mt][Nt];
#pragma unroll
                for (int mi = 0; mi < Mt; ++mi) {
#pragma unroll
                    for (int ni = 0; ni < Nt; ++ni) acc[mi][ni] = 0.0f;
                }

                esimd_lsc::config_2d_mem_access<std::uint32_t, 8, 8, 1> cfg_a(
                    reinterpret_cast<const std::uint32_t*>(w_codes), a_pitch - 1,
                    static_cast<std::uint32_t>(n) - 1, a_pitch - 1, 0, 0);
                esimd_lsc::config_2d_mem_access<std::int8_t, 16, 32, 1> cfg_b(
                    x_i8, b_pitch - 1, static_cast<std::uint32_t>(k) - 1, b_pitch - 1, 0, 0);

                for (int g = 0; g < k_groups; ++g) {
                    const int kk0 = g * 64;
                    esimd::simd<std::uint32_t, 32> a0[Mt], a1[Mt];
                    float ws[Mt][8];
#pragma unroll
                    for (int mi = 0; mi < Mt; ++mi) {
                        cfg_a.set_x(static_cast<std::uint32_t>(g * 8));
                        cfg_a.set_y(static_cast<std::uint32_t>(m0 + mi * 8));
                        auto a_full = esimd_lsc::lsc_load_2d<std::uint32_t, 8, 8, 1, false, false>(
                            cfg_a);
                        auto a2d = a_full.template bit_cast_view<std::uint32_t, 8, 8>();
                        a0[mi].template bit_cast_view<std::uint32_t, 8, 4>() =
                            a2d.template select<8, 1, 4, 1>(0, 0);
                        a1[mi].template bit_cast_view<std::uint32_t, 8, 4>() =
                            a2d.template select<8, 1, 4, 1>(0, 4);
#pragma unroll
                        for (int r = 0; r < 8; ++r) {
                            ws[mi][r] = static_cast<float>(
                                w_scales[static_cast<std::size_t>(m0 + mi * 8 + r) *
                                             static_cast<std::size_t>(k_groups) +
                                         static_cast<std::size_t>(g)]);
                        }
                    }

#pragma unroll
                    for (int ni = 0; ni < Nt; ++ni) {
                        cfg_b.set_x(static_cast<std::uint32_t>(n0 + ni * 16));
                        cfg_b.set_y(static_cast<std::uint32_t>(kk0));
                        auto b0_raw =
                            esimd_lsc::lsc_load_2d<std::int8_t, 16, 32, 1, false, true>(cfg_b);
                        esimd::simd<std::uint32_t, 128> b0 =
                            b0_raw.template bit_cast_view<std::uint32_t>();
                        cfg_b.set_y(static_cast<std::uint32_t>(kk0 + 32));
                        auto b1_raw =
                            esimd_lsc::lsc_load_2d<std::int8_t, 16, 32, 1, false, true>(cfg_b);
                        esimd::simd<std::uint32_t, 128> b1 =
                            b1_raw.template bit_cast_view<std::uint32_t>();
                        esimd::simd<float, 16> xs = esimd::block_load<float, 16>(
                            x_scale + static_cast<std::size_t>(g) * static_cast<std::size_t>(t_stride) +
                            static_cast<std::size_t>(n0 + ni * 16));
#pragma unroll
                        for (int mi = 0; mi < Mt; ++mi) {
                            esimd::simd<std::int32_t, 128> tmp(0);
                            tmp = esimd_xmx::dpas<8, 8, std::int32_t, std::int32_t, std::uint32_t,
                                                  std::uint32_t, esimd_xmx::dpas_argument_type::s8,
                                                  esimd_xmx::dpas_argument_type::s4>(tmp, b0, a0[mi]);
                            tmp = esimd_xmx::dpas<8, 8, std::int32_t, std::int32_t, std::uint32_t,
                                                  std::uint32_t, esimd_xmx::dpas_argument_type::s8,
                                                  esimd_xmx::dpas_argument_type::s4>(tmp, b1, a1[mi]);
                            auto tmp_f = esimd::convert<float>(tmp);
                            auto acc2d = acc[mi][ni].template bit_cast_view<float, 8, 16>();
                            auto tmp2d = tmp_f.template bit_cast_view<float, 8, 16>();
#pragma unroll
                            for (int r = 0; r < 8; ++r) {
                                acc2d.row(r) += tmp2d.row(r) * (xs * ws[mi][r]);
                            }
                        }
                    }
                }

#pragma unroll
                for (int mi = 0; mi < Mt; ++mi) {
#pragma unroll
                    for (int ni = 0; ni < Nt; ++ni) {
                        auto acc2d = acc[mi][ni].template bit_cast_view<float, 8, 16>();
                        esimd::simd<std::uint32_t, 16> col_idx(static_cast<std::uint32_t>(n0 + ni * 16), 1u);
                        esimd::simd_mask<16> pred = col_idx < static_cast<std::uint32_t>(t);
#pragma unroll
                        for (int r = 0; r < 8; ++r) {
                            esimd::simd<float, 16> row_f = acc2d.row(r);
                            esimd::simd<std::uint32_t, 16> u =
                                row_f.template bit_cast_view<std::uint32_t>();
                            u += 0x7fffu + ((u >> 16) & 1u);
                            esimd::simd<std::uint16_t, 16> b16 =
                                esimd::convert<std::uint16_t>(u >> 16);
                            esimd::simd<std::uint64_t, 16> byte_off =
                                (esimd::convert<std::uint64_t>(col_idx) *
                                     static_cast<std::uint64_t>(n) +
                                 static_cast<std::uint64_t>(m0 + mi * 8 + r)) *
                                2ull;
                            esimd::scatter<std::uint16_t, 16>(out, byte_off, b16, pred);
                        }
                    }
                }
            });
    });
}

// --- 5e. U4Z8_G16_FP16 Decode GEMV (T in {1, 4, 8}, coalesced uint4 + ^0x88888888u + half2 scale) ---
template <int TUnroll>
struct U4Z8G16AluGemvKernel;

template <int TUnroll>
sycl::event launch_u4z8_g16_alu_gemv(sycl::queue& q, const std::uint8_t* w_codes,
                                     const sycl::half* w_scales, const std::uint16_t* x,
                                     std::uint16_t* out, int n, int k, int t) {
    static constexpr int kSgsPerWg  = 8;
    static constexpr int kWgThreads = kSgsPerWg * kSubGroupSize;
    static constexpr int kRowsPerSg = 2;
    static constexpr int kRowsPerWg = kSgsPerWg * kRowsPerSg; // 16
    const std::size_t num_wgs       = static_cast<std::size_t>(n / kRowsPerWg);
    const int k_groups              = k / 16;

    return q.submit([&](sycl::handler& cgh) {
        cgh.parallel_for<U4Z8G16AluGemvKernel<TUnroll>>(
            sycl::nd_range<1>{num_wgs * static_cast<std::size_t>(kWgThreads),
                              static_cast<std::size_t>(kWgThreads)},
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                auto sg         = it.get_sub_group();
                const int tid   = static_cast<int>(it.get_local_linear_id());
                const int sg_id = tid >> 4;
                const int lane  = tid & 15;
                const int row0  = static_cast<int>(it.get_group_linear_id()) * kRowsPerWg +
                                  sg_id * kRowsPerSg;
                const int row1 = row0 + 1;
                const std::size_t row0_c =
                    static_cast<std::size_t>(row0) * static_cast<std::size_t>(k / 2);
                const std::size_t row1_c =
                    static_cast<std::size_t>(row1) * static_cast<std::size_t>(k / 2);
                const std::size_t row0_s =
                    static_cast<std::size_t>(row0) * static_cast<std::size_t>(k_groups);
                const std::size_t row1_s =
                    static_cast<std::size_t>(row1) * static_cast<std::size_t>(k_groups);

                float acc0[TUnroll];
                float acc1[TUnroll];
#pragma unroll
                for (int col = 0; col < TUnroll; ++col) {
                    acc0[col] = 0.0f;
                    acc1[col] = 0.0f;
                }

                // Step K by 512 (32 G16 groups, 2 groups = 16B uint4 per lane).
                for (int k0 = 0; k0 < k; k0 += 512) {
                    const int g_base       = (k0 >> 4) + lane * 2;
                    const std::size_t koff = static_cast<std::size_t>(k0 >> 1) +
                                             static_cast<std::size_t>(lane * 16);
                    const auto c4_0 = *reinterpret_cast<const sycl::uint4*>(w_codes + row0_c + koff);
                    const auto c4_1 = *reinterpret_cast<const sycl::uint4*>(w_codes + row1_c + koff);
                    const auto s0_p = *reinterpret_cast<const sycl::half2*>(
                        w_scales + row0_s + static_cast<std::size_t>(g_base));
                    const auto s1_p = *reinterpret_cast<const sycl::half2*>(
                        w_scales + row1_s + static_cast<std::size_t>(g_base));
                    const float sc0[2] = {static_cast<float>(s0_p.x()), static_cast<float>(s0_p.y())};
                    const float sc1[2] = {static_cast<float>(s1_p.x()), static_cast<float>(s1_p.y())};
                    const std::uint32_t cw0[4] = {c4_0.x(), c4_0.y(), c4_0.z(), c4_0.w()};
                    const std::uint32_t cw1[4] = {c4_1.x(), c4_1.y(), c4_1.z(), c4_1.w()};

#pragma unroll
                    for (int half = 0; half < 2; ++half) {
                        float d0[TUnroll];
                        float d1[TUnroll];
#pragma unroll
                        for (int col = 0; col < TUnroll; ++col) {
                            d0[col] = 0.0f;
                            d1[col] = 0.0f;
                        }
#pragma unroll
                        for (int sub = 0; sub < 2; ++sub) {
                            const int p            = half * 2 + sub;
                            const std::uint32_t w0 = cw0[p] ^ 0x88888888u;
                            const std::uint32_t w1 = cw1[p] ^ 0x88888888u;
                            float q0[8], q1[8];
#pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                const int sh0 = 28 - j * 8;
                                const int sh1 = 24 - j * 8;
                                q0[2 * j + 0] = static_cast<float>(static_cast<std::int32_t>(w0 << sh0) >> 28);
                                q0[2 * j + 1] = static_cast<float>(static_cast<std::int32_t>(w0 << sh1) >> 28);
                                q1[2 * j + 0] = static_cast<float>(static_cast<std::int32_t>(w1 << sh0) >> 28);
                                q1[2 * j + 1] = static_cast<float>(static_cast<std::int32_t>(w1 << sh1) >> 28);
                            }
                            const std::size_t x_koff = static_cast<std::size_t>(k0 + lane * 32 + p * 8);
#pragma unroll
                            for (int col = 0; col < TUnroll; ++col) {
                                if (col < t) {
                                    const auto xv = *reinterpret_cast<const sycl::uint4*>(
                                        x + static_cast<std::size_t>(col) * static_cast<std::size_t>(k) +
                                        x_koff);
                                    const std::uint32_t xw[4] = {xv.x(), xv.y(), xv.z(), xv.w()};
#pragma unroll
                                    for (int j = 0; j < 4; ++j) {
                                        const float xf0 = sycl::bit_cast<float>(xw[j] << 16);
                                        const float xf1 = sycl::bit_cast<float>(xw[j] & 0xffff0000u);
                                        d0[col] = sycl::fma(q0[2 * j + 0], xf0, d0[col]);
                                        d0[col] = sycl::fma(q0[2 * j + 1], xf1, d0[col]);
                                        d1[col] = sycl::fma(q1[2 * j + 0], xf0, d1[col]);
                                        d1[col] = sycl::fma(q1[2 * j + 1], xf1, d1[col]);
                                    }
                                }
                            }
                        }
#pragma unroll
                        for (int col = 0; col < TUnroll; ++col) {
                            if (col < t) {
                                acc0[col] = sycl::fma(d0[col], sc0[half], acc0[col]);
                                acc1[col] = sycl::fma(d1[col], sc1[half], acc1[col]);
                            }
                        }
                    }
                }

#pragma unroll
                for (int col = 0; col < TUnroll; ++col) {
                    if (col < t) {
                        const float s0 = sycl::reduce_over_group(sg, acc0[col], sycl::plus<float>());
                        const float s1 = sycl::reduce_over_group(sg, acc1[col], sycl::plus<float>());
                        if (lane == 0) {
                            const std::size_t col_off =
                                static_cast<std::size_t>(col) * static_cast<std::size_t>(n);
                            out[col_off + static_cast<std::size_t>(row0)] = f32_to_bf16_bits(s0);
                            out[col_off + static_cast<std::size_t>(row1)] = f32_to_bf16_bits(s1);
                        }
                    }
                }
            });
    });
}

// --- 5f. U4Z8_G16_FP16 W4A16 GEMM (exact G16 dequant -> BF16 XMX + Direct B) ---
template <int Bm, int Bn, int SgM, int SgN>
struct U4Z8G16W4A16XmxKernel;

template <int Bm, int Bn, int SgM, int SgN>
sycl::event launch_u4z8_g16_w4a16_xmx(sycl::queue& q, const std::uint8_t* w_codes,
                                      const sycl::half* w_scales, const bf16* x_rm,
                                      std::uint16_t* out, int n, int k, int t, int t_stride) {
    static constexpr int kNumSgs     = SgM * SgN;
    static constexpr int kWgThreads  = kNumSgs * kSubGroupSize;
    static constexpr int kMt         = (Bm / SgM) / 8;
    static constexpr int kNt         = (Bn / SgN) / 16;
    static constexpr int kStrideBf16 = 72;
    static constexpr int kStrideVec  = 9;
    const std::size_t grid_m         = static_cast<std::size_t>(n / Bm);
    const std::size_t grid_n         = static_cast<std::size_t>((t + Bn - 1) / Bn);
    const int k_tiles                = k / 64;
    const int k_groups16             = k / 16;
    bf16* x_nc                       = const_cast<bf16*>(x_rm);

    return q.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<sycl::uint4, 1> a_slm(
            sycl::range<1>{static_cast<std::size_t>(2 * Bm * kStrideVec)}, cgh);
        cgh.parallel_for<U4Z8G16W4A16XmxKernel<Bm, Bn, SgM, SgN>>(
            sycl::nd_range<2>{
                sycl::range<2>{grid_m * static_cast<std::size_t>(kWgThreads), grid_n},
                sycl::range<2>{static_cast<std::size_t>(kWgThreads), std::size_t{1}}},
            [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
                auto wg          = it.get_group();
                auto sg          = it.get_sub_group();
                const int tid    = static_cast<int>(it.get_local_id(0));
                const int sg_id  = tid >> 4;
                const int lane   = tid & 15;
                const int wg_m0  = static_cast<int>(it.get_group(0)) * Bm;
                const int sg_m_o = (sg_id / SgN) * (kMt * 8);
                const int m0     = wg_m0 + sg_m_o;
                const int n0     = static_cast<int>(it.get_group(1)) * Bn + (sg_id % SgN) * (kNt * 16);

                auto a_base = local_u4_as_bf16_ptr(a_slm);
                auto b_ptr  = sycl::address_space_cast<sycl::access::address_space::global_space,
                                                       sycl::access::decorated::no>(x_nc);

                sycl_matrix::joint_matrix<sycl::sub_group, float, sycl_matrix::use::accumulator, 8,
                                          16>
                    sub_c[kMt][kNt];
#pragma unroll
                for (int mi = 0; mi < kMt; ++mi) {
#pragma unroll
                    for (int ni = 0; ni < kNt; ++ni) {
                        sycl_matrix::joint_matrix_fill(sg, sub_c[mi][ni], 0.0f);
                    }
                }

                const auto load_a_slot = [&](int kt, int slot) {
                    const std::size_t sbase = static_cast<std::size_t>(slot * Bm * kStrideVec);
                    for (int task = tid; task < Bm * 8; task += kWgThreads) {
                        const int lr   = task >> 3;
                        const int widx = task & 7; // 8 nibbles; pair of words shares one G16 scale
                        const int row  = wg_m0 + lr;
                        const std::uint32_t raw = *reinterpret_cast<const std::uint32_t*>(
                            w_codes + static_cast<std::size_t>(row) * static_cast<std::size_t>(k / 2) +
                            static_cast<std::size_t>(kt * 32 + widx * 4));
                        const int g16  = kt * 4 + (widx >> 1);
                        const float sc = static_cast<float>(
                            w_scales[static_cast<std::size_t>(row) *
                                         static_cast<std::size_t>(k_groups16) +
                                     static_cast<std::size_t>(g16)]);
                        a_slm[sbase + static_cast<std::size_t>(lr * kStrideVec + widx)] =
                            dequant_s4_u32_to_bf16x8_u4(raw ^ 0x88888888u, sc);
                    }
                };

                load_a_slot(0, 0);
                sycl::group_barrier(wg);

                for (int kt = 0; kt < k_tiles; ++kt) {
                    const int cur = kt & 1;
                    const int nxt = cur ^ 1;
                    if (kt + 1 < k_tiles) load_a_slot(kt + 1, nxt);

                    const int kk0 = kt * 64;
                    auto a_cur    = a_base + cur * (Bm * kStrideBf16);
#pragma unroll
                    for (int sub = 0; sub < 4; ++sub) {
                        sycl_matrix::joint_matrix<sycl::sub_group, bf16, sycl_matrix::use::a, 8, 16,
                                                  sycl_matrix::layout::row_major>
                            sub_a[kMt];
                        sycl_matrix::joint_matrix<sycl::sub_group, bf16, sycl_matrix::use::b, 16, 16,
                                                  sycl_matrix::layout::row_major>
                            sub_b[kNt];
#pragma unroll
                        for (int mi = 0; mi < kMt; ++mi) {
                            sycl_matrix::joint_matrix_load(
                                sg, sub_a[mi],
                                a_cur + (sg_m_o + mi * 8) * kStrideBf16 + sub * 16, kStrideBf16);
                        }
#pragma unroll
                        for (int ni = 0; ni < kNt; ++ni) {
                            sycl_matrix::joint_matrix_load(
                                sg, sub_b[ni],
                                b_ptr +
                                    static_cast<std::size_t>(kk0 + sub * 16) *
                                        static_cast<std::size_t>(t_stride) +
                                    static_cast<std::size_t>(n0 + ni * 16),
                                static_cast<std::size_t>(t_stride));
                        }
#pragma unroll
                        for (int mi = 0; mi < kMt; ++mi) {
#pragma unroll
                            for (int ni = 0; ni < kNt; ++ni) {
                                sycl_matrix::joint_matrix_mad(sg, sub_c[mi][ni], sub_a[mi],
                                                              sub_b[ni], sub_c[mi][ni]);
                            }
                        }
                    }
                    if (kt + 1 < k_tiles) sycl::group_barrier(wg);
                }

#pragma unroll
                for (int mi = 0; mi < kMt; ++mi) {
#pragma unroll
                    for (int ni = 0; ni < kNt; ++ni) {
                        const int out_col = n0 + ni * 16 + lane;
                        auto wi           = sycl::ext::oneapi::detail::get_wi_data(sg, sub_c[mi][ni]);
                        if (out_col < t) {
                            const std::size_t col_off =
                                static_cast<std::size_t>(out_col) * static_cast<std::size_t>(n);
#pragma unroll
                            for (int r = 0; r < 8; ++r) {
                                out[col_off + static_cast<std::size_t>(m0 + mi * 8 + r)] =
                                    f32_to_bf16_bits(static_cast<float>(wi[r]));
                            }
                        }
                    }
                }
            });
    });
}

// --- 5g. U4Z8_G16_FP16 W4A8 SYCL joint_matrix GEMM (G16->G32 rescale into int8 [-128..112] -> INT8 XMX) ---
template <int Bm, int Bn, int SgM, int SgN>
struct U4Z8G16W4A8SyclKernel;

template <int Bm, int Bn, int SgM, int SgN>
sycl::event launch_u4z8_g16_w4a8_sycl(sycl::queue& q, const std::uint8_t* w_codes,
                                      const sycl::half* w_scales, const std::int8_t* x_i8,
                                      const float* x_scale_g32, std::uint16_t* out, int n, int k,
                                      int t, int t_stride) {
    static constexpr int kNumSgs    = SgM * SgN;
    static constexpr int kWgThreads = kNumSgs * kSubGroupSize;
    static constexpr int kMt        = (Bm / SgM) / 8;
    static constexpr int kNt        = (Bn / SgN) / 16;
    static constexpr int kStrideI8  = 80;
    static constexpr int kStrideVec = 5;
    const std::size_t grid_m        = static_cast<std::size_t>(n / Bm);
    const std::size_t grid_n        = static_cast<std::size_t>((t + Bn - 1) / Bn);
    const int k_tiles               = k / 64;
    const int k_groups16            = k / 16;
    std::int8_t* x_nc               = const_cast<std::int8_t*>(x_i8);

    return q.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<sycl::uint4, 1> a_slm(
            sycl::range<1>{static_cast<std::size_t>(2 * Bm * kStrideVec)}, cgh);
        sycl::local_accessor<float, 1> a_sc_slm(
            sycl::range<1>{static_cast<std::size_t>(2 * Bm * 2)}, cgh);
        cgh.parallel_for<U4Z8G16W4A8SyclKernel<Bm, Bn, SgM, SgN>>(
            sycl::nd_range<2>{
                sycl::range<2>{grid_m * static_cast<std::size_t>(kWgThreads), grid_n},
                sycl::range<2>{static_cast<std::size_t>(kWgThreads), std::size_t{1}}},
            [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
                auto wg          = it.get_group();
                auto sg          = it.get_sub_group();
                const int tid    = static_cast<int>(it.get_local_id(0));
                const int sg_id  = tid >> 4;
                const int lane   = tid & 15;
                const int wg_m0  = static_cast<int>(it.get_group(0)) * Bm;
                const int sg_m_o = (sg_id / SgN) * (kMt * 8);
                const int m0     = wg_m0 + sg_m_o;
                const int n0     = static_cast<int>(it.get_group(1)) * Bn + (sg_id % SgN) * (kNt * 16);

                auto a_base = local_u4_as_i8_ptr(a_slm);
                auto b_ptr  = sycl::address_space_cast<sycl::access::address_space::global_space,
                                                       sycl::access::decorated::no>(x_nc);

                float acc[kMt][kNt][8];
#pragma unroll
                for (int mi = 0; mi < kMt; ++mi) {
#pragma unroll
                    for (int ni = 0; ni < kNt; ++ni) {
#pragma unroll
                        for (int r = 0; r < 8; ++r) acc[mi][ni][r] = 0.0f;
                    }
                }

                const auto pack_rescaled8 = [](std::uint32_t w, float ratio) -> sycl::uint2 {
                    auto conv = [&](int sh) -> std::uint32_t {
                        const int q  = static_cast<int>(static_cast<std::int32_t>(w << sh) >> 28);
                        const float f = sycl::clamp(sycl::rint(static_cast<float>(q) * ratio),
                                                    -128.0f, 127.0f);
                        return static_cast<std::uint32_t>(
                            static_cast<std::uint8_t>(static_cast<std::int8_t>(f)));
                    };
                    const std::uint32_t lo = conv(28) | (conv(24) << 8) | (conv(20) << 16) |
                                             (conv(16) << 24);
                    const std::uint32_t hi = conv(12) | (conv(8) << 8) | (conv(4) << 16) |
                                             (conv(0) << 24);
                    return sycl::uint2(lo, hi);
                };

                const auto load_a_slot = [&](int kt, int slot) {
                    const std::size_t sbase  = static_cast<std::size_t>(slot * Bm * kStrideVec);
                    const std::size_t scbase = static_cast<std::size_t>(slot * Bm * 2);
                    for (int task = tid; task < Bm * 4; task += kWgThreads) {
                        const int lr       = task >> 2;
                        const int g_sub    = task & 3; // 0..3 -> 16 elements (one G16 group)
                        const int pair_idx = g_sub >> 1;
                        const int row      = wg_m0 + lr;
                        const auto raw2    = *reinterpret_cast<const sycl::uint2*>(
                            w_codes + static_cast<std::size_t>(row) * static_cast<std::size_t>(k / 2) +
                            static_cast<std::size_t>(kt * 32 + g_sub * 8));
                        const auto sp_h2 = *reinterpret_cast<const sycl::half2*>(
                            w_scales +
                            static_cast<std::size_t>(row) * static_cast<std::size_t>(k_groups16) +
                            static_cast<std::size_t>(kt * 4 + pair_idx * 2));
                        const float s0    = static_cast<float>(sp_h2.x());
                        const float s1    = static_cast<float>(sp_h2.y());
                        const float s_max = sycl::fmax(s0, s1);
                        if ((g_sub & 1) == 0) {
                            a_sc_slm[scbase + static_cast<std::size_t>(lr * 2 + pair_idx)] =
                                s_max * 0.0625f;
                        }
                        const float my_s  = (g_sub & 1) ? s1 : s0;
                        const float ratio = (s_max > 0.0f) ? (16.0f * (my_s / s_max)) : 0.0f;
                        const auto u0     = pack_rescaled8(raw2.x() ^ 0x88888888u, ratio);
                        const auto u1     = pack_rescaled8(raw2.y() ^ 0x88888888u, ratio);
                        a_slm[sbase + static_cast<std::size_t>(lr * kStrideVec + g_sub)] =
                            sycl::uint4(u0.x(), u0.y(), u1.x(), u1.y());
                    }
                };

                load_a_slot(0, 0);
                sycl::group_barrier(wg);

                for (int kt = 0; kt < k_tiles; ++kt) {
                    const int cur = kt & 1;
                    const int nxt = cur ^ 1;
                    if (kt + 1 < k_tiles) load_a_slot(kt + 1, nxt);

                    auto a_cur               = a_base + cur * (Bm * kStrideI8);
                    const std::size_t scbase = static_cast<std::size_t>(cur * Bm * 2);
#pragma unroll
                    for (int sub = 0; sub < 2; ++sub) {
                        const int g32 = kt * 2 + sub;
                        const int kk  = g32 * 32;
                        sycl_matrix::joint_matrix<sycl::sub_group, std::int8_t, sycl_matrix::use::b,
                                                  32, 16, sycl_matrix::layout::row_major>
                            sub_b[kNt];
                        float xs[kNt];
#pragma unroll
                        for (int ni = 0; ni < kNt; ++ni) {
                            sycl_matrix::joint_matrix_load(
                                sg, sub_b[ni],
                                b_ptr +
                                    static_cast<std::size_t>(kk) *
                                        static_cast<std::size_t>(t_stride) +
                                    static_cast<std::size_t>(n0 + ni * 16),
                                static_cast<std::size_t>(t_stride));
                            xs[ni] = x_scale_g32[static_cast<std::size_t>(g32) *
                                                     static_cast<std::size_t>(t_stride) +
                                                 static_cast<std::size_t>(n0 + ni * 16 + lane)];
                        }
                        const int local_row = (lane < kMt * 8) ? (sg_m_o + lane) : sg_m_o;
                        const float ws_lane =
                            a_sc_slm[scbase + static_cast<std::size_t>(local_row * 2 + sub)];
#pragma unroll
                        for (int mi = 0; mi < kMt; ++mi) {
                            sycl_matrix::joint_matrix<sycl::sub_group, std::int8_t,
                                                      sycl_matrix::use::a, 8, 32,
                                                      sycl_matrix::layout::row_major>
                                sub_a;
                            sycl_matrix::joint_matrix_load(
                                sg, sub_a, a_cur + (sg_m_o + mi * 8) * kStrideI8 + sub * 32,
                                kStrideI8);
#pragma unroll
                            for (int ni = 0; ni < kNt; ++ni) {
                                sycl_matrix::joint_matrix<sycl::sub_group, std::int32_t,
                                                          sycl_matrix::use::accumulator, 8, 16>
                                    tmp_c;
                                sycl_matrix::joint_matrix_fill(sg, tmp_c, 0);
                                sycl_matrix::joint_matrix_mad(sg, tmp_c, sub_a, sub_b[ni], tmp_c);
                                auto wi = sycl::ext::oneapi::detail::get_wi_data(sg, tmp_c);
#pragma unroll
                                for (int r = 0; r < 8; ++r) {
                                    const float ws_r = sycl::select_from_group(
                                        sg, ws_lane, static_cast<std::uint32_t>(mi * 8 + r));
                                    acc[mi][ni][r] = sycl::fma(
                                        static_cast<float>(static_cast<std::int32_t>(wi[r])),
                                        ws_r * xs[ni], acc[mi][ni][r]);
                                }
                            }
                        }
                    }
                    if (kt + 1 < k_tiles) sycl::group_barrier(wg);
                }

#pragma unroll
                for (int mi = 0; mi < kMt; ++mi) {
#pragma unroll
                    for (int ni = 0; ni < kNt; ++ni) {
                        const int out_col = n0 + ni * 16 + lane;
                        if (out_col < t) {
                            const std::size_t col_off =
                                static_cast<std::size_t>(out_col) * static_cast<std::size_t>(n);
#pragma unroll
                            for (int r = 0; r < 8; ++r) {
                                out[col_off + static_cast<std::size_t>(m0 + mi * 8 + r)] =
                                    f32_to_bf16_bits(acc[mi][ni][r]);
                            }
                        }
                    }
                }
            });
    });
}

// --- 5h. Q8_G32_FP16 Decode GEMV (T in {1, 4, 8}, coalesced 16B uint4 int8, delayed G32 scale) ---
template <int TUnroll>
struct Q8G32AluGemvKernel;

template <int TUnroll>
sycl::event launch_q8_g32_alu_gemv(sycl::queue& q, const std::int8_t* w_codes,
                                   const sycl::half* w_scales, const std::uint16_t* x,
                                   std::uint16_t* out, int n, int k, int t) {
    static constexpr int kSgsPerWg  = 8;
    static constexpr int kWgThreads = kSgsPerWg * kSubGroupSize;
    static constexpr int kRowsPerSg = 2;
    static constexpr int kRowsPerWg = kSgsPerWg * kRowsPerSg; // 16
    const std::size_t num_wgs       = static_cast<std::size_t>(n / kRowsPerWg);
    const int k_groups              = k / 32;

    return q.submit([&](sycl::handler& cgh) {
        cgh.parallel_for<Q8G32AluGemvKernel<TUnroll>>(
            sycl::nd_range<1>{num_wgs * static_cast<std::size_t>(kWgThreads),
                              static_cast<std::size_t>(kWgThreads)},
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                auto sg         = it.get_sub_group();
                const int tid   = static_cast<int>(it.get_local_linear_id());
                const int sg_id = tid >> 4;
                const int lane  = tid & 15;
                const int row0  = static_cast<int>(it.get_group_linear_id()) * kRowsPerWg +
                                  sg_id * kRowsPerSg;
                const int row1 = row0 + 1;
                const std::size_t row0_c =
                    static_cast<std::size_t>(row0) * static_cast<std::size_t>(k);
                const std::size_t row1_c =
                    static_cast<std::size_t>(row1) * static_cast<std::size_t>(k);
                const std::size_t row0_s =
                    static_cast<std::size_t>(row0) * static_cast<std::size_t>(k_groups);
                const std::size_t row1_s =
                    static_cast<std::size_t>(row1) * static_cast<std::size_t>(k_groups);

                float acc0[TUnroll];
                float acc1[TUnroll];
#pragma unroll
                for (int col = 0; col < TUnroll; ++col) {
                    acc0[col] = 0.0f;
                    acc1[col] = 0.0f;
                }

                // Step K by 256 (8 G32 groups, 16 lanes * 16B uint4 = 256B = 4 full cachelines/row).
                for (int k0 = 0; k0 < k; k0 += 256) {
                    const int g_mine       = (k0 >> 5) + (lane >> 1);
                    const std::size_t koff = static_cast<std::size_t>(k0 + lane * 16);
                    const auto c4_0 = *reinterpret_cast<const sycl::uint4*>(w_codes + row0_c + koff);
                    const auto c4_1 = *reinterpret_cast<const sycl::uint4*>(w_codes + row1_c + koff);
                    const float sc0 = static_cast<float>(w_scales[row0_s + static_cast<std::size_t>(g_mine)]);
                    const float sc1 = static_cast<float>(w_scales[row1_s + static_cast<std::size_t>(g_mine)]);
                    const std::uint32_t cw0[4] = {c4_0.x(), c4_0.y(), c4_0.z(), c4_0.w()};
                    const std::uint32_t cw1[4] = {c4_1.x(), c4_1.y(), c4_1.z(), c4_1.w()};

                    float d0[TUnroll];
                    float d1[TUnroll];
#pragma unroll
                    for (int col = 0; col < TUnroll; ++col) {
                        d0[col] = 0.0f;
                        d1[col] = 0.0f;
                    }

#pragma unroll
                    for (int p = 0; p < 2; ++p) {
                        const auto b0a = sycl::bit_cast<sycl::char4>(cw0[2 * p + 0]);
                        const auto b0b = sycl::bit_cast<sycl::char4>(cw0[2 * p + 1]);
                        const auto b1a = sycl::bit_cast<sycl::char4>(cw1[2 * p + 0]);
                        const auto b1b = sycl::bit_cast<sycl::char4>(cw1[2 * p + 1]);
                        const float q0[8] = {
                            static_cast<float>(b0a.x()), static_cast<float>(b0a.y()),
                            static_cast<float>(b0a.z()), static_cast<float>(b0a.w()),
                            static_cast<float>(b0b.x()), static_cast<float>(b0b.y()),
                            static_cast<float>(b0b.z()), static_cast<float>(b0b.w())};
                        const float q1[8] = {
                            static_cast<float>(b1a.x()), static_cast<float>(b1a.y()),
                            static_cast<float>(b1a.z()), static_cast<float>(b1a.w()),
                            static_cast<float>(b1b.x()), static_cast<float>(b1b.y()),
                            static_cast<float>(b1b.z()), static_cast<float>(b1b.w())};
                        const std::size_t x_koff = koff + static_cast<std::size_t>(p * 8);
#pragma unroll
                        for (int col = 0; col < TUnroll; ++col) {
                            if (col < t) {
                                const auto xv = *reinterpret_cast<const sycl::uint4*>(
                                    x + static_cast<std::size_t>(col) * static_cast<std::size_t>(k) +
                                    x_koff);
                                const std::uint32_t xw[4] = {xv.x(), xv.y(), xv.z(), xv.w()};
#pragma unroll
                                for (int j = 0; j < 4; ++j) {
                                    const float xf0 = sycl::bit_cast<float>(xw[j] << 16);
                                    const float xf1 = sycl::bit_cast<float>(xw[j] & 0xffff0000u);
                                    d0[col] = sycl::fma(q0[2 * j + 0], xf0, d0[col]);
                                    d0[col] = sycl::fma(q0[2 * j + 1], xf1, d0[col]);
                                    d1[col] = sycl::fma(q1[2 * j + 0], xf0, d1[col]);
                                    d1[col] = sycl::fma(q1[2 * j + 1], xf1, d1[col]);
                                }
                            }
                        }
                    }

#pragma unroll
                    for (int col = 0; col < TUnroll; ++col) {
                        if (col < t) {
                            acc0[col] = sycl::fma(d0[col], sc0, acc0[col]);
                            acc1[col] = sycl::fma(d1[col], sc1, acc1[col]);
                        }
                    }
                }

#pragma unroll
                for (int col = 0; col < TUnroll; ++col) {
                    if (col < t) {
                        const float s0 = sycl::reduce_over_group(sg, acc0[col], sycl::plus<float>());
                        const float s1 = sycl::reduce_over_group(sg, acc1[col], sycl::plus<float>());
                        if (lane == 0) {
                            const std::size_t col_off =
                                static_cast<std::size_t>(col) * static_cast<std::size_t>(n);
                            out[col_off + static_cast<std::size_t>(row0)] = f32_to_bf16_bits(s0);
                            out[col_off + static_cast<std::size_t>(row1)] = f32_to_bf16_bits(s1);
                        }
                    }
                }
            });
    });
}

// --- 5i. Q8_G32_FP16 W8A8 SYCL joint_matrix GEMM (Direct-Global A & B -> 367 TOPS INT8 XMX) ---
template <int Bm, int Bn, int SgM, int SgN>
struct Q8G32W8A8SyclKernel;

template <int Bm, int Bn, int SgM, int SgN>
sycl::event launch_q8_g32_w8a8_sycl(sycl::queue& q, const std::int8_t* w_codes,
                                    const sycl::half* w_scales, const std::int8_t* x_i8,
                                    const float* x_scale, std::uint16_t* out, int n, int k, int t,
                                    int t_stride) {
    static constexpr int kNumSgs    = SgM * SgN;
    static constexpr int kWgThreads = kNumSgs * kSubGroupSize;
    static constexpr int kMt        = (Bm / SgM) / 8;
    static constexpr int kNt        = (Bn / SgN) / 16;
    const std::size_t grid_m        = static_cast<std::size_t>(n / Bm);
    const std::size_t grid_n        = static_cast<std::size_t>((t + Bn - 1) / Bn);
    const int k_groups              = k / 32;
    std::int8_t* w_nc               = const_cast<std::int8_t*>(w_codes);
    std::int8_t* x_nc               = const_cast<std::int8_t*>(x_i8);

    return q.submit([&](sycl::handler& cgh) {
        cgh.parallel_for<Q8G32W8A8SyclKernel<Bm, Bn, SgM, SgN>>(
            sycl::nd_range<2>{
                sycl::range<2>{grid_m * static_cast<std::size_t>(kWgThreads), grid_n},
                sycl::range<2>{static_cast<std::size_t>(kWgThreads), std::size_t{1}}},
            [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
                auto sg         = it.get_sub_group();
                const int tid   = static_cast<int>(it.get_local_id(0));
                const int sg_id = tid >> 4;
                const int lane  = tid & 15;
                const int m0    = static_cast<int>(it.get_group(0)) * Bm + (sg_id / SgN) * (kMt * 8);
                const int n0    = static_cast<int>(it.get_group(1)) * Bn + (sg_id % SgN) * (kNt * 16);

                auto a_ptr = sycl::address_space_cast<sycl::access::address_space::global_space,
                                                      sycl::access::decorated::no>(w_nc);
                auto b_ptr = sycl::address_space_cast<sycl::access::address_space::global_space,
                                                      sycl::access::decorated::no>(x_nc);

                float acc[kMt][kNt][8];
#pragma unroll
                for (int mi = 0; mi < kMt; ++mi) {
#pragma unroll
                    for (int ni = 0; ni < kNt; ++ni) {
#pragma unroll
                        for (int r = 0; r < 8; ++r) acc[mi][ni][r] = 0.0f;
                    }
                }

                const int ws_row = (lane < kMt * 8) ? (m0 + lane) : m0;
                // Unroll 8 groups (K=256) to load 8 FP16 scales in 1 coalesced 16B uint4 per row!
                for (int g0 = 0; g0 < k_groups; g0 += 8) {
                    const auto ws_u4 = *reinterpret_cast<const sycl::uint4*>(
                        w_scales +
                        static_cast<std::size_t>(ws_row) * static_cast<std::size_t>(k_groups) +
                        static_cast<std::size_t>(g0));
                    const sycl::half2 h0 = sycl::bit_cast<sycl::half2>(ws_u4.x());
                    const sycl::half2 h1 = sycl::bit_cast<sycl::half2>(ws_u4.y());
                    const sycl::half2 h2 = sycl::bit_cast<sycl::half2>(ws_u4.z());
                    const sycl::half2 h3 = sycl::bit_cast<sycl::half2>(ws_u4.w());
                    const float ws8[8]   = {
                        static_cast<float>(h0.x()), static_cast<float>(h0.y()),
                        static_cast<float>(h1.x()), static_cast<float>(h1.y()),
                        static_cast<float>(h2.x()), static_cast<float>(h2.y()),
                        static_cast<float>(h3.x()), static_cast<float>(h3.y())};
#pragma unroll
                    for (int dg = 0; dg < 8; ++dg) {
                        const int g  = g0 + dg;
                        const int kk = g * 32;
                        sycl_matrix::joint_matrix<sycl::sub_group, std::int8_t, sycl_matrix::use::b,
                                                  32, 16, sycl_matrix::layout::row_major>
                            sub_b[kNt];
                        float xs[kNt];
#pragma unroll
                        for (int ni = 0; ni < kNt; ++ni) {
                            sycl_matrix::joint_matrix_load(
                                sg, sub_b[ni],
                                b_ptr +
                                    static_cast<std::size_t>(kk) *
                                        static_cast<std::size_t>(t_stride) +
                                    static_cast<std::size_t>(n0 + ni * 16),
                                static_cast<std::size_t>(t_stride));
                            xs[ni] = x_scale[static_cast<std::size_t>(g) *
                                                 static_cast<std::size_t>(t_stride) +
                                             static_cast<std::size_t>(n0 + ni * 16 + lane)];
                        }
#pragma unroll
                        for (int mi = 0; mi < kMt; ++mi) {
                            sycl_matrix::joint_matrix<sycl::sub_group, std::int8_t,
                                                      sycl_matrix::use::a, 8, 32,
                                                      sycl_matrix::layout::row_major>
                                sub_a;
                            sycl_matrix::joint_matrix_load(
                                sg, sub_a,
                                a_ptr +
                                    static_cast<std::size_t>(m0 + mi * 8) *
                                        static_cast<std::size_t>(k) +
                                    static_cast<std::size_t>(kk),
                                static_cast<std::size_t>(k));
#pragma unroll
                            for (int ni = 0; ni < kNt; ++ni) {
                                sycl_matrix::joint_matrix<sycl::sub_group, std::int32_t,
                                                          sycl_matrix::use::accumulator, 8, 16>
                                    tmp_c;
                                sycl_matrix::joint_matrix_fill(sg, tmp_c, 0);
                                sycl_matrix::joint_matrix_mad(sg, tmp_c, sub_a, sub_b[ni], tmp_c);
                                auto wi = sycl::ext::oneapi::detail::get_wi_data(sg, tmp_c);
#pragma unroll
                                for (int r = 0; r < 8; ++r) {
                                    const float ws_r = sycl::select_from_group(
                                        sg, ws8[dg], static_cast<std::uint32_t>(mi * 8 + r));
                                    acc[mi][ni][r] = sycl::fma(
                                        static_cast<float>(static_cast<std::int32_t>(wi[r])),
                                        ws_r * xs[ni], acc[mi][ni][r]);
                                }
                            }
                        }
                    }
                }

#pragma unroll
                for (int mi = 0; mi < kMt; ++mi) {
#pragma unroll
                    for (int ni = 0; ni < kNt; ++ni) {
                        const int out_col = n0 + ni * 16 + lane;
                        if (out_col < t) {
                            const std::size_t col_off =
                                static_cast<std::size_t>(out_col) * static_cast<std::size_t>(n);
#pragma unroll
                            for (int r = 0; r < 8; ++r) {
                                out[col_off + static_cast<std::size_t>(m0 + mi * 8 + r)] =
                                    f32_to_bf16_bits(acc[mi][ni][r]);
                            }
                        }
                    }
                }
            });
    });
}

// --- 5j. Q8_G32_FP16 W8A8 Intel ESIMD s8 x s8 XMX GEMM (Direct lsc_load_2d, ZERO SLM, ZERO spill) ---
template <int TgM, int TgN, int Mt, int Nt>
struct Q8G32W8A8EsimdKernel;

template <int TgM, int TgN, int Mt, int Nt>
sycl::event launch_q8_g32_w8a8_esimd(sycl::queue& q, const std::int8_t* w_codes,
                                     const sycl::half* w_scales, const std::int8_t* x_i8,
                                     const float* x_scale, std::uint16_t* out, int n, int k, int t,
                                     int t_stride) {
    static constexpr int kBm = TgM * Mt * 8;
    static constexpr int kBn = TgN * Nt * 16;
    const std::size_t grid_m = static_cast<std::size_t>(n / kBm);
    const std::size_t grid_n = static_cast<std::size_t>((t + kBn - 1) / kBn);

    return q.submit([&](sycl::handler& cgh) {
        cgh.parallel_for<Q8G32W8A8EsimdKernel<TgM, TgN, Mt, Nt>>(
            sycl::nd_range<2>{
                sycl::range<2>{grid_m * static_cast<std::size_t>(TgM),
                               grid_n * static_cast<std::size_t>(TgN)},
                sycl::range<2>{static_cast<std::size_t>(TgM), static_cast<std::size_t>(TgN)}},
            [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
                const int m0                = static_cast<int>(it.get_global_id(0)) * (Mt * 8);
                const int n0                = static_cast<int>(it.get_global_id(1)) * (Nt * 16);
                const int k_groups          = k / 32;
                const std::uint32_t a_pitch = static_cast<std::uint32_t>(k);
                const std::uint32_t b_pitch = static_cast<std::uint32_t>(t_stride);

                esimd::simd<float, 128> acc[Mt][Nt];
#pragma unroll
                for (int mi = 0; mi < Mt; ++mi) {
#pragma unroll
                    for (int ni = 0; ni < Nt; ++ni) acc[mi][ni] = 0.0f;
                }

                esimd_lsc::config_2d_mem_access<std::uint32_t, 8, 8, 1> cfg_a(
                    reinterpret_cast<const std::uint32_t*>(w_codes), a_pitch - 1,
                    static_cast<std::uint32_t>(n) - 1, a_pitch - 1, 0, 0);
                esimd_lsc::config_2d_mem_access<std::int8_t, 16, 32, 1> cfg_b(
                    x_i8, b_pitch - 1, static_cast<std::uint32_t>(k) - 1, b_pitch - 1, 0, 0);

                for (int g = 0; g < k_groups; ++g) {
                    const int kk = g * 32;
                    esimd::simd<std::uint32_t, 64> a_mat[Mt];
                    float ws[Mt][8];
#pragma unroll
                    for (int mi = 0; mi < Mt; ++mi) {
                        cfg_a.set_x(static_cast<std::uint32_t>(g * 8));
                        cfg_a.set_y(static_cast<std::uint32_t>(m0 + mi * 8));
                        a_mat[mi] = esimd_lsc::lsc_load_2d<std::uint32_t, 8, 8, 1, false, false>(
                            cfg_a);
#pragma unroll
                        for (int r = 0; r < 8; ++r) {
                            ws[mi][r] = static_cast<float>(
                                w_scales[static_cast<std::size_t>(m0 + mi * 8 + r) *
                                             static_cast<std::size_t>(k_groups) +
                                         static_cast<std::size_t>(g)]);
                        }
                    }

#pragma unroll
                    for (int ni = 0; ni < Nt; ++ni) {
                        cfg_b.set_x(static_cast<std::uint32_t>(n0 + ni * 16));
                        cfg_b.set_y(static_cast<std::uint32_t>(kk));
                        auto b_raw =
                            esimd_lsc::lsc_load_2d<std::int8_t, 16, 32, 1, false, true>(cfg_b);
                        esimd::simd<std::uint32_t, 128> b_mat =
                            b_raw.template bit_cast_view<std::uint32_t>();
                        esimd::simd<float, 16> xs = esimd::block_load<float, 16>(
                            x_scale + static_cast<std::size_t>(g) * static_cast<std::size_t>(t_stride) +
                            static_cast<std::size_t>(n0 + ni * 16));
#pragma unroll
                        for (int mi = 0; mi < Mt; ++mi) {
                            esimd::simd<std::int32_t, 128> tmp(0);
                            tmp = esimd_xmx::dpas<8, 8, std::int32_t, std::int32_t, std::uint32_t,
                                                  std::uint32_t, esimd_xmx::dpas_argument_type::s8,
                                                  esimd_xmx::dpas_argument_type::s8>(tmp, b_mat,
                                                                                     a_mat[mi]);
                            auto tmp_f = esimd::convert<float>(tmp);
                            auto acc2d = acc[mi][ni].template bit_cast_view<float, 8, 16>();
                            auto tmp2d = tmp_f.template bit_cast_view<float, 8, 16>();
#pragma unroll
                            for (int r = 0; r < 8; ++r) {
                                acc2d.row(r) += tmp2d.row(r) * (xs * ws[mi][r]);
                            }
                        }
                    }
                }

#pragma unroll
                for (int mi = 0; mi < Mt; ++mi) {
#pragma unroll
                    for (int ni = 0; ni < Nt; ++ni) {
                        auto acc2d = acc[mi][ni].template bit_cast_view<float, 8, 16>();
                        esimd::simd<std::uint32_t, 16> col_idx(static_cast<std::uint32_t>(n0 + ni * 16), 1u);
                        esimd::simd_mask<16> pred = col_idx < static_cast<std::uint32_t>(t);
#pragma unroll
                        for (int r = 0; r < 8; ++r) {
                            esimd::simd<float, 16> row_f = acc2d.row(r);
                            esimd::simd<std::uint32_t, 16> u =
                                row_f.template bit_cast_view<std::uint32_t>();
                            u += 0x7fffu + ((u >> 16) & 1u);
                            esimd::simd<std::uint16_t, 16> b16 =
                                esimd::convert<std::uint16_t>(u >> 16);
                            esimd::simd<std::uint64_t, 16> byte_off =
                                (esimd::convert<std::uint64_t>(col_idx) *
                                     static_cast<std::uint64_t>(n) +
                                 static_cast<std::uint64_t>(m0 + mi * 8 + r)) *
                                2ull;
                            esimd::scatter<std::uint16_t, 16>(out, byte_off, b16, pred);
                        }
                    }
                }
            });
    });
}

// ---------------------------------------------------------------------------
// FP64 Host Oracle & Col-0 Bit-Invariance Checker
// ---------------------------------------------------------------------------

struct Col0Diff {
    std::size_t differing_words = 0;
    std::uint16_t max_xor_bits  = 0;
};

Col0Diff compare_col0(const std::vector<std::uint16_t>& ref,
                      const std::vector<std::uint16_t>& obs) noexcept {
    Col0Diff d;
    const std::size_t count = std::min(ref.size(), obs.size());
    for (std::size_t i = 0; i < count; ++i) {
        const std::uint16_t x = static_cast<std::uint16_t>(ref[i] ^ obs[i]);
        if (x != 0) {
            ++d.differing_words;
            if (x > d.max_xor_bits) d.max_xor_bits = x;
        }
    }
    return d;
}

template <typename WeightFixture>
double evaluate_fp64_oracle(sycl::queue& q, const WeightFixture& w,
                            const std::vector<std::uint16_t>& h_x,
                            const DeviceBuf<std::uint16_t>& d_out, int t,
                            std::vector<std::uint16_t>& out_col0) {
    const int n = w.n;
    const int k = w.k;
    out_col0.resize(static_cast<std::size_t>(n));
    q.memcpy(out_col0.data(), d_out.data(), static_cast<std::size_t>(n) * sizeof(std::uint16_t))
        .wait_and_throw();

    std::vector<std::uint16_t> last_col;
    std::vector<int> cols_to_check;
    cols_to_check.push_back(0);
    if (t > 1) {
        cols_to_check.push_back(t - 1);
        last_col.resize(static_cast<std::size_t>(n));
        q.memcpy(last_col.data(),
                 d_out.data() + static_cast<std::size_t>(t - 1) * static_cast<std::size_t>(n),
                 static_cast<std::size_t>(n) * sizeof(std::uint16_t))
            .wait_and_throw();
    }

    // Check exact scale-tile boundary rows + deterministic random rows (test_muse_projections.cpp).
    const int boundary_rows[8] = {
        0,
        std::min(31, n - 1),
        std::min(32, n - 1),
        std::min(127, n - 1),
        std::min(128, n - 1),
        std::max(0, n / 2 - 1),
        std::min(n / 2, n - 1),
        n - 1,
    };
    std::mt19937 rng(static_cast<std::uint32_t>(n ^ (k * 31) ^ (t * 131)));
    double error = 0.0;
    double power = 0.0;

    for (int col : cols_to_check) {
        const std::vector<std::uint16_t>& obs = (col == 0) ? out_col0 : last_col;
        const std::size_t x_col_off =
            static_cast<std::size_t>(col) * static_cast<std::size_t>(k);
        for (int s = 0; s < 37; ++s) {
            const int row = (s < 8) ? boundary_rows[s] : static_cast<int>(rng() % static_cast<std::uint32_t>(n));
            double ref    = 0.0;
            for (int i = 0; i < k; ++i) {
                ref += static_cast<double>(bf16_bits_to_f32(h_x[x_col_off + static_cast<std::size_t>(i)])) *
                       w.logical_weight_fp64(row, i);
            }
            const double diff = ref - static_cast<double>(bf16_bits_to_f32(obs[static_cast<std::size_t>(row)]));
            error += diff * diff;
            power += ref * ref;
        }
    }
    return (power > 0.0) ? std::sqrt(error / power) : std::sqrt(error);
}

struct RaceRow {
    std::string shape_name;
    std::string fmt;
    int n                      = 0;
    int k                      = 0;
    int t                      = 0;
    std::string kernel_name;
    double med_ms              = 0.0;
    double gbs                 = 0.0;
    double pct_608             = 0.0;
    double tflops              = 0.0;
    std::size_t col0_diff_cnt  = 0;
    std::uint16_t col0_max_xor = 0;
    double rel_l2              = std::numeric_limits<double>::quiet_NaN();
    bool pass                  = true;
};

void print_race_table_header() {
    std::printf("%-10s %-8s %-13s %4s %-15s %8s %7s %6s %7s %11s %9s %s\n",
                "shape", "fmt", "N x K", "T", "kernel", "med ms", "GB/s", "%608", "TF/TOPS",
                "col0_diff", "rel_l2", "status");
    std::printf("----------------------------------------------------------------------------------------------------------------\n");
}

void print_race_row(const RaceRow& r) {
    char dims[24];
    std::snprintf(dims, sizeof(dims), "%dx%d", r.n, r.k);
    char diff_str[24];
    std::snprintf(diff_str, sizeof(diff_str), "%zu(0x%04x)", r.col0_diff_cnt,
                  static_cast<unsigned>(r.col0_max_xor));
    char l2_str[16];
    if (std::isfinite(r.rel_l2)) {
        std::snprintf(l2_str, sizeof(l2_str), "%.6f", r.rel_l2);
    } else {
        std::snprintf(l2_str, sizeof(l2_str), "skip");
    }
    std::printf("%-10s %-8s %-13s %4d %-15s %8.3f %7.1f %5.1f%% %7.2f %11s %9s %s\n",
                r.shape_name.c_str(), r.fmt.c_str(), dims, r.t, r.kernel_name.c_str(), r.med_ms,
                r.gbs, r.pct_608, r.tflops, diff_str, l2_str, r.pass ? "PASS" : "FAIL");
}

bool run_nvfp4_shape_race(sycl::queue& q, const char* name, int n, int k, std::uint32_t seed,
                          const Options& opt, std::vector<RaceRow>& all_rows) {
    constexpr int kTokenCounts[6] = {1, 4, 8, 16, 64, 256};
    constexpr int kMaxT           = 256;

    std::printf("\n--- Building & uploading NVFP4_MUL %s [%d, %d] (BlockScaleK16M128x4) ---\n",
                name, n, k);
    const Nvfp4HostFixture host_w = make_nvfp4_fixture(n, k, seed);
    const auto h_x                = make_activations_bf16(k, kMaxT, static_cast<std::uint32_t>(n + k));

    DeviceBuf<std::uint8_t> d_codes(q, host_w.codes.size());
    DeviceBuf<std::uint8_t> d_scales(q, host_w.scales.size());
    DeviceBuf<std::uint16_t> d_x(q, h_x.size());
    DeviceBuf<std::uint16_t> d_out(q, static_cast<std::size_t>(n) * kMaxT);

    q.memcpy(d_codes.data(), host_w.codes.data(), d_codes.bytes()).wait_and_throw();
    q.memcpy(d_scales.data(), host_w.scales.data(), d_scales.bytes()).wait_and_throw();
    q.memcpy(d_x.data(), h_x.data(), d_x.bytes()).wait_and_throw();

    const std::size_t weight_bytes = host_w.codes.size() + host_w.scales.size() + sizeof(float);
    const int shape_warmup = (n >= 100000) ? std::min(opt.warmup, 4) : opt.warmup;
    const int shape_iters  = (n >= 100000) ? std::min(opt.iters, 12) : opt.iters;

    bool all_ok = true;
    std::vector<std::uint16_t> alu_col0_ref;
    std::vector<std::uint16_t> dpas_col0_ref;
    std::vector<std::uint16_t> slm_col0_ref;

    print_race_table_header();

    auto record_run = [&](const char* kname, int t, std::vector<std::uint16_t>& col0_ref,
                          auto&& launch_fn) {
        // Clear output before verification launch so stale columns cannot mask bugs.
        q.memset(d_out.data(), 0, static_cast<std::size_t>(n) * static_cast<std::size_t>(t) * 2)
            .wait_and_throw();

        const TimingStats st = benchmark_kernel(q, shape_warmup, shape_iters, launch_fn);

        const std::size_t act_bytes =
            (static_cast<std::size_t>(k) + static_cast<std::size_t>(n)) *
            static_cast<std::size_t>(t) * sizeof(std::uint16_t);
        const double total_bytes = static_cast<double>(weight_bytes + act_bytes);
        const double flops       = 2.0 * static_cast<double>(n) * static_cast<double>(k) *
                                   static_cast<double>(t);

        RaceRow row;
        row.shape_name  = name;
        row.fmt         = "NVFP4";
        row.n           = n;
        row.k           = k;
        row.t           = t;
        row.kernel_name = kname;
        row.med_ms      = st.median_ns * 1e-6;
        row.gbs         = total_bytes / st.median_ns;
        row.pct_608     = row.gbs / kNominalMemoryGbs * 100.0;
        row.tflops      = flops / (st.median_ns * 1e3);

        if (opt.verify_oracle) {
            std::vector<std::uint16_t> col0;
            row.rel_l2 = evaluate_fp64_oracle(q, host_w, h_x, d_out, t, col0);
            if (col0_ref.empty()) {
                col0_ref = std::move(col0);
            } else {
                const Col0Diff diff = compare_col0(col0_ref, col0);
                row.col0_diff_cnt   = diff.differing_words;
                row.col0_max_xor    = diff.max_xor_bits;
            }
            row.pass = std::isfinite(row.rel_l2) && (row.rel_l2 < kOracleRelL2Limit) &&
                       (row.col0_diff_cnt == 0);
            if (!row.pass) all_ok = false;
        }
        print_race_row(row);
        all_rows.push_back(row);
    };

    for (int t : kTokenCounts) {
        // (a) Pure SIMD16 ALU W4A16 GEMV for T in {1, 4, 8, 16}
        if (t == 1) {
            record_run("alu_gemv", t, alu_col0_ref, [&]() {
                return launch_nvfp4_alu_gemv<1>(q, d_codes.data(), d_scales.data(),
                                                host_w.weight_scale, d_x.data(), d_out.data(), n, k,
                                                t);
            });
        } else if (t == 4) {
            record_run("alu_gemv", t, alu_col0_ref, [&]() {
                return launch_nvfp4_alu_gemv<4>(q, d_codes.data(), d_scales.data(),
                                                host_w.weight_scale, d_x.data(), d_out.data(), n, k,
                                                t);
            });
        } else if (t == 8) {
            record_run("alu_gemv", t, alu_col0_ref, [&]() {
                return launch_nvfp4_alu_gemv<8>(q, d_codes.data(), d_scales.data(),
                                                host_w.weight_scale, d_x.data(), d_out.data(), n, k,
                                                t);
            });
        } else if (t == 16) {
            record_run("alu_gemv", t, alu_col0_ref, [&]() {
                return launch_nvfp4_alu_gemv<16>(q, d_codes.data(), d_scales.data(),
                                                 host_w.weight_scale, d_x.data(), d_out.data(), n,
                                                 k, t);
            });
        }

        // (b) SG16 joint_matrix DPAS-GEMV for T in {1, 4, 8, 16}
        if (t <= 16) {
            record_run("dpas_gemv", t, dpas_col0_ref, [&]() {
                return launch_nvfp4_dpas_gemv(q, d_codes.data(), d_scales.data(),
                                              host_w.weight_scale, d_x.data(), d_out.data(), n, k,
                                              t);
            });
        }

        // (c) Double-buffered 128 KiB SLM dequant -> BF16 XMX joint_matrix GEMM for T in {16, 64, 256}
        if (t == 16) {
            record_run("slm_xmx_gemm", t, slm_col0_ref, [&]() {
                return launch_nvfp4_slm_xmx_gemm<64, 16, 4, 1>(q, d_codes.data(), d_scales.data(),
                                                               host_w.weight_scale, d_x.data(),
                                                               d_out.data(), n, k, t);
            });
        } else if (t >= 64) {
            record_run("slm_xmx_gemm", t, slm_col0_ref, [&]() {
                return launch_nvfp4_slm_xmx_gemm<64, 64, 4, 2>(q, d_codes.data(), d_scales.data(),
                                                               host_w.weight_scale, d_x.data(),
                                                               d_out.data(), n, k, t);
            });
        }
    }

    if (opt.verify_oracle && !dpas_col0_ref.empty() && !slm_col0_ref.empty()) {
        const Col0Diff cross = compare_col0(dpas_col0_ref, slm_col0_ref);
        std::printf("  [Cross-Kernel Col-0 Check] dpas_gemv(T=1) vs slm_xmx_gemm(T=16): "
                    "%zu differing words (max_xor=0x%04x) %s\n",
                    cross.differing_words, static_cast<unsigned>(cross.max_xor_bits),
                    (cross.differing_words == 0) ? "[BIT-IDENTICAL PASS]" : "[DIFF]");
        if (cross.differing_words != 0) all_ok = false;
    }

    return all_ok;
}

bool run_bf16_lm_head_race(sycl::queue& q, const Options& opt, std::vector<RaceRow>& all_rows) {
    constexpr int n               = 202112;
    constexpr int k               = 6656;
    constexpr int kTokenCounts[6] = {1, 4, 8, 16, 64, 256};
    constexpr int kMaxT           = 256;

    std::printf("\n--- Building & uploading BF16 lm_head [%d, %d] (%.2f GiB) ---\n", n, k,
                static_cast<double>(static_cast<std::size_t>(n) * k * 2) /
                    (1024.0 * 1024.0 * 1024.0));
    const Bf16HostFixture host_w = make_bf16_fixture(n, k, 441u);
    const auto h_x               = make_activations_bf16(k, kMaxT, static_cast<std::uint32_t>(n + k));

    DeviceBuf<bf16> d_w(q, host_w.weights.size());
    DeviceBuf<std::uint16_t> d_x(q, h_x.size());
    DeviceBuf<bf16> d_x_rm(q, static_cast<std::size_t>(k) * static_cast<std::size_t>(padded_t_stride(kMaxT)));
    DeviceBuf<std::uint16_t> d_out(q, static_cast<std::size_t>(n) * kMaxT);

    q.memcpy(d_w.data(), host_w.weights.data(), d_w.bytes()).wait_and_throw();
    q.memcpy(d_x.data(), h_x.data(), d_x.bytes()).wait_and_throw();

    const std::size_t weight_bytes = host_w.weights.size() * sizeof(std::uint16_t);
    const int shape_warmup         = std::min(opt.warmup, 4);
    const int shape_iters          = std::min(opt.iters, 12);

    bool all_ok = true;
    std::vector<std::uint16_t> alu_col0_ref;
    std::vector<std::uint16_t> dpas_col0_ref;
    std::vector<std::uint16_t> slm_col0_ref;
    std::vector<std::uint16_t> direct_col0_ref;

    print_race_table_header();

    auto record_run_stats = [&](const char* kname, int t, std::vector<std::uint16_t>& col0_ref,
                                const TimingStats& st) {
        const std::size_t act_bytes =
            (static_cast<std::size_t>(k) + static_cast<std::size_t>(n)) *
            static_cast<std::size_t>(t) * sizeof(std::uint16_t);
        const double total_bytes = static_cast<double>(weight_bytes + act_bytes);
        const double flops       = 2.0 * static_cast<double>(n) * static_cast<double>(k) *
                                   static_cast<double>(t);

        RaceRow row;
        row.shape_name  = "lm_head";
        row.fmt         = "BF16";
        row.n           = n;
        row.k           = k;
        row.t           = t;
        row.kernel_name = kname;
        row.med_ms      = st.median_ns * 1e-6;
        row.gbs         = total_bytes / st.median_ns;
        row.pct_608     = row.gbs / kNominalMemoryGbs * 100.0;
        row.tflops      = flops / (st.median_ns * 1e3);

        if (opt.verify_oracle) {
            std::vector<std::uint16_t> col0;
            row.rel_l2 = evaluate_fp64_oracle(q, host_w, h_x, d_out, t, col0);
            if (col0_ref.empty()) {
                col0_ref = std::move(col0);
            } else {
                const Col0Diff diff = compare_col0(col0_ref, col0);
                row.col0_diff_cnt   = diff.differing_words;
                row.col0_max_xor    = diff.max_xor_bits;
            }
            row.pass = std::isfinite(row.rel_l2) && (row.rel_l2 < kOracleRelL2Limit) &&
                       (row.col0_diff_cnt == 0);
            if (!row.pass) all_ok = false;
        }
        print_race_row(row);
        all_rows.push_back(row);
    };

    auto record_run = [&](const char* kname, int t, std::vector<std::uint16_t>& col0_ref,
                          auto&& launch_fn) {
        q.memset(d_out.data(), 0, static_cast<std::size_t>(n) * static_cast<std::size_t>(t) * 2)
            .wait_and_throw();
        const TimingStats st = benchmark_kernel(q, shape_warmup, shape_iters, launch_fn);
        record_run_stats(kname, t, col0_ref, st);
    };

    auto record_pipe = [&](const char* kname, int t, std::vector<std::uint16_t>& col0_ref,
                           auto&& launch_pair_fn) {
        q.memset(d_out.data(), 0, static_cast<std::size_t>(n) * static_cast<std::size_t>(t) * 2)
            .wait_and_throw();
        const TimingStats st = benchmark_pipeline(q, shape_warmup, shape_iters, launch_pair_fn);
        record_run_stats(kname, t, col0_ref, st);
    };

    for (int t : kTokenCounts) {
        if (t == 1) {
            record_run("alu_gemv", t, alu_col0_ref, [&]() {
                return launch_bf16_alu_gemv<1>(q, d_w.data(), d_x.data(), d_out.data(), n, k, t);
            });
        } else if (t == 4) {
            record_run("alu_gemv", t, alu_col0_ref, [&]() {
                return launch_bf16_alu_gemv<4>(q, d_w.data(), d_x.data(), d_out.data(), n, k, t);
            });
        } else if (t == 8) {
            record_run("alu_gemv", t, alu_col0_ref, [&]() {
                return launch_bf16_alu_gemv<8>(q, d_w.data(), d_x.data(), d_out.data(), n, k, t);
            });
        } else if (t == 16) {
            record_run("alu_gemv", t, alu_col0_ref, [&]() {
                return launch_bf16_alu_gemv<16>(q, d_w.data(), d_x.data(), d_out.data(), n, k, t);
            });
        }

        if (t <= 16) {
            record_run("dpas_gemv", t, dpas_col0_ref, [&]() {
                return launch_bf16_dpas_gemv(q, d_w.data(), d_x.data(), d_out.data(), n, k, t);
            });
        }

        const int ts = padded_t_stride(t);
        if (t == 16) {
            record_run("slm_xmx_gemm", t, slm_col0_ref, [&]() {
                return launch_bf16_slm_xmx_gemm<64, 16, 4, 1>(q, d_w.data(), d_x.data(),
                                                              d_out.data(), n, k, t);
            });
            record_pipe("direct_xmx_gemm", t, direct_col0_ref, [&]() {
                sycl::event e1 = launch_transpose_x_bf16(q, d_x.data(), d_x_rm.data(), k, t, ts);
                sycl::event e2 = launch_bf16_direct_xmx_gemm<64, 16, 8, 1>(
                    q, d_w.data(), d_x_rm.data(), d_out.data(), n, k, t, ts);
                return std::make_pair(e1, e2);
            });
        } else if (t == 64) {
            record_run("slm_xmx_gemm", t, slm_col0_ref, [&]() {
                return launch_bf16_slm_xmx_gemm<64, 64, 4, 2>(q, d_w.data(), d_x.data(),
                                                              d_out.data(), n, k, t);
            });
            record_pipe("direct_xmx_gemm", t, direct_col0_ref, [&]() {
                sycl::event e1 = launch_transpose_x_bf16(q, d_x.data(), d_x_rm.data(), k, t, ts);
                sycl::event e2 = launch_bf16_direct_xmx_gemm<128, 64, 4, 4>(
                    q, d_w.data(), d_x_rm.data(), d_out.data(), n, k, t, ts);
                return std::make_pair(e1, e2);
            });
        } else if (t == 256) {
            record_run("slm_xmx_gemm", t, slm_col0_ref, [&]() {
                return launch_bf16_slm_xmx_gemm<64, 64, 4, 2>(q, d_w.data(), d_x.data(),
                                                              d_out.data(), n, k, t);
            });
            record_pipe("direct_xmx_gemm", t, direct_col0_ref, [&]() {
                sycl::event e1 = launch_transpose_x_bf16(q, d_x.data(), d_x_rm.data(), k, t, ts);
                sycl::event e2 = launch_bf16_direct_xmx_gemm<128, 128, 4, 4>(
                    q, d_w.data(), d_x_rm.data(), d_out.data(), n, k, t, ts);
                return std::make_pair(e1, e2);
            });
        }
    }

    if (opt.verify_oracle && !dpas_col0_ref.empty() && !slm_col0_ref.empty()) {
        const Col0Diff cross = compare_col0(dpas_col0_ref, slm_col0_ref);
        std::printf("  [Cross-Kernel Col-0 Check] bf16_dpas_gemv(T=1) vs bf16_slm_xmx_gemm(T=16): "
                    "%zu differing words (max_xor=0x%04x) %s\n",
                    cross.differing_words, static_cast<unsigned>(cross.max_xor_bits),
                    (cross.differing_words == 0) ? "[BIT-IDENTICAL PASS]" : "[DIFF]");
        if (cross.differing_words != 0) all_ok = false;
    }

    return all_ok;
}

void print_winner_summary(const char* title, const std::vector<RaceRow>& rows) {
    if (rows.empty()) return;
    std::printf("\n========================================================================\n");
    std::printf("%s\n", title);
    std::printf("========================================================================\n");
    std::printf("%-10s %-8s %4s %-15s %8s %7s %6s %7s %9s\n", "shape", "fmt", "T", "winner",
                "med ms", "GB/s", "%608", "TF/TOPS", "rel_l2");
    std::printf("------------------------------------------------------------------------------------\n");

    for (std::size_t i = 0; i < rows.size(); ++i) {
        bool already_printed = false;
        for (std::size_t j = 0; j < i; ++j) {
            if (rows[j].shape_name == rows[i].shape_name && rows[j].fmt == rows[i].fmt &&
                rows[j].t == rows[i].t) {
                already_printed = true;
                break;
            }
        }
        if (already_printed) continue;

        const RaceRow* best = &rows[i];
        for (std::size_t j = i + 1; j < rows.size(); ++j) {
            if (rows[j].shape_name == rows[i].shape_name && rows[j].fmt == rows[i].fmt &&
                rows[j].t == rows[i].t && rows[j].med_ms < best->med_ms) {
                best = &rows[j];
            }
        }
        char l2_str[16];
        if (std::isfinite(best->rel_l2)) std::snprintf(l2_str, sizeof(l2_str), "%.6f", best->rel_l2);
        else std::snprintf(l2_str, sizeof(l2_str), "skip");
        std::printf("%-10s %-8s %4d %-15s %8.3f %7.1f %5.1f%% %7.2f %9s\n",
                    best->shape_name.c_str(), best->fmt.c_str(), best->t, best->kernel_name.c_str(),
                    best->med_ms, best->gbs, best->pct_608, best->tflops, l2_str);
    }
}

// ---------------------------------------------------------------------------
// Section 5 Runners: Q4_G64_FP16, U4Z8_G16_FP16, Q8_G32_FP16 across Muse Glimmer
// ---------------------------------------------------------------------------

bool run_q4_g64_shape_race(sycl::queue& q, const char* name, int n, int k, std::uint32_t seed,
                           const Options& opt, std::vector<RaceRow>& all_rows) {
    constexpr int kTokenCounts[6] = {1, 4, 8, 16, 64, 256};
    constexpr int kMaxT           = 256;

    std::printf("\n--- Building & uploading Q4_G64_FP16 %s [%d, %d] (RowSplit, 0.53125 B/param) ---\n",
                name, n, k);
    const Q4G64HostFixture host_w = make_q4_g64_fixture(n, k, seed);
    const auto h_x                = make_activations_bf16(k, kMaxT, static_cast<std::uint32_t>(n + k));

    const int max_stride = padded_t_stride(kMaxT);
    DeviceBuf<std::uint8_t> d_codes(q, host_w.codes.size());
    DeviceBuf<sycl::half> d_scales(q, host_w.scales.size());
    DeviceBuf<std::uint16_t> d_x(q, h_x.size());
    DeviceBuf<bf16> d_x_rm(q, static_cast<std::size_t>(k) * static_cast<std::size_t>(max_stride));
    DeviceBuf<std::int8_t> d_x_i8(q, static_cast<std::size_t>(k) * static_cast<std::size_t>(max_stride));
    DeviceBuf<float> d_x_sc(q, static_cast<std::size_t>(k / 64) * static_cast<std::size_t>(max_stride));
    DeviceBuf<std::uint16_t> d_out(q, static_cast<std::size_t>(n) * kMaxT);

    q.memcpy(d_codes.data(), host_w.codes.data(), d_codes.bytes()).wait_and_throw();
    q.memcpy(d_scales.data(), host_w.scales.data(), d_scales.bytes()).wait_and_throw();
    q.memcpy(d_x.data(), h_x.data(), d_x.bytes()).wait_and_throw();

    const std::size_t weight_bytes = host_w.codes.size() + host_w.scales.size() * sizeof(std::uint16_t);
    const int shape_warmup         = (n >= 100000) ? std::min(opt.warmup, 4) : opt.warmup;
    const int shape_iters          = (n >= 100000) ? std::min(opt.iters, 12) : opt.iters;

    bool all_ok = true;
    std::vector<std::uint16_t> gemv_col0, w4a16_col0, w4a8_sycl_col0, w4a8_esimd_col0;

    print_race_table_header();

    auto finalize = [&](const char* kname, int t, double rel_limit,
                        std::vector<std::uint16_t>& col0_ref, const TimingStats& st) {
        const std::size_t act_bytes =
            (static_cast<std::size_t>(k) + static_cast<std::size_t>(n)) *
            static_cast<std::size_t>(t) * sizeof(std::uint16_t);
        const double total_bytes = static_cast<double>(weight_bytes + act_bytes);
        const double ops = 2.0 * static_cast<double>(n) * static_cast<double>(k) *
                           static_cast<double>(t);
        RaceRow row;
        row.shape_name  = name;
        row.fmt         = "Q4_G64";
        row.n           = n;
        row.k           = k;
        row.t           = t;
        row.kernel_name = kname;
        row.med_ms      = st.median_ns * 1e-6;
        row.gbs         = total_bytes / st.median_ns;
        row.pct_608     = row.gbs / kNominalMemoryGbs * 100.0;
        row.tflops      = ops / (st.median_ns * 1e3);
        if (opt.verify_oracle) {
            std::vector<std::uint16_t> col0;
            row.rel_l2 = evaluate_fp64_oracle(q, host_w, h_x, d_out, t, col0);
            if (col0_ref.empty()) {
                col0_ref = std::move(col0);
            } else {
                const Col0Diff diff = compare_col0(col0_ref, col0);
                row.col0_diff_cnt   = diff.differing_words;
                row.col0_max_xor    = diff.max_xor_bits;
            }
            row.pass = std::isfinite(row.rel_l2) && (row.rel_l2 < rel_limit) &&
                       (row.col0_diff_cnt == 0);
            if (!row.pass) all_ok = false;
        }
        print_race_row(row);
        all_rows.push_back(row);
    };

    auto run_single = [&](const char* kname, int t, double rel_limit,
                          std::vector<std::uint16_t>& col0_ref, auto&& fn) {
        q.memset(d_out.data(), 0, static_cast<std::size_t>(n) * static_cast<std::size_t>(t) * 2)
            .wait_and_throw();
        finalize(kname, t, rel_limit, col0_ref, benchmark_kernel(q, shape_warmup, shape_iters, fn));
    };

    auto run_pipe = [&](const char* kname, int t, double rel_limit,
                        std::vector<std::uint16_t>& col0_ref, auto&& pair_fn) {
        q.memset(d_out.data(), 0, static_cast<std::size_t>(n) * static_cast<std::size_t>(t) * 2)
            .wait_and_throw();
        finalize(kname, t, rel_limit, col0_ref,
                 benchmark_pipeline(q, shape_warmup, shape_iters, pair_fn));
    };

    for (int t : kTokenCounts) {
        if (t == 1) {
            run_single("gemv_alu", t, kOracleRelL2Limit, gemv_col0, [&]() {
                return launch_q4_g64_alu_gemv<1>(q, d_codes.data(), d_scales.data(), d_x.data(),
                                                 d_out.data(), n, k, t);
            });
        } else if (t == 4) {
            run_single("gemv_alu", t, kOracleRelL2Limit, gemv_col0, [&]() {
                return launch_q4_g64_alu_gemv<4>(q, d_codes.data(), d_scales.data(), d_x.data(),
                                                 d_out.data(), n, k, t);
            });
        } else if (t == 8) {
            run_single("gemv_alu", t, kOracleRelL2Limit, gemv_col0, [&]() {
                return launch_q4_g64_alu_gemv<8>(q, d_codes.data(), d_scales.data(), d_x.data(),
                                                 d_out.data(), n, k, t);
            });
        }

        if (t >= 8) {
            const int ts = padded_t_stride(t);
            if (t <= 16) {
                run_pipe("w4a16_xmx", t, kOracleRelL2Limit, w4a16_col0, [&]() {
                    sycl::event e1 = launch_transpose_x_bf16(q, d_x.data(), d_x_rm.data(), k, t, ts);
                    sycl::event e2 = launch_q4_g64_w4a16_xmx<64, 16, 8, 1>(
                        q, d_codes.data(), d_scales.data(), d_x_rm.data(), d_out.data(), n, k, t, ts);
                    return std::make_pair(e1, e2);
                });
                run_pipe("w4a8_sycl", t, kOracleRelL2LimitA8, w4a8_sycl_col0, [&]() {
                    sycl::event e1 = launch_quant_x_bf16_to_i8<64>(q, d_x.data(), d_x_i8.data(),
                                                                   d_x_sc.data(), k, t, ts);
                    sycl::event e2 = launch_q4_g64_w4a8_sycl<64, 16, 8, 1>(
                        q, d_codes.data(), d_scales.data(), d_x_i8.data(), d_x_sc.data(),
                        d_out.data(), n, k, t, ts);
                    return std::make_pair(e1, e2);
                });
                run_pipe("w4a8_esimd_s4", t, kOracleRelL2LimitA8, w4a8_esimd_col0, [&]() {
                    sycl::event e1 = launch_quant_x_bf16_to_i8<64>(q, d_x.data(), d_x_i8.data(),
                                                                   d_x_sc.data(), k, t, ts);
                    sycl::event e2 = launch_q4_g64_w4a8_esimd<8, 1, 2, 1>(
                        q, d_codes.data(), d_scales.data(), d_x_i8.data(), d_x_sc.data(),
                        d_out.data(), n, k, t, ts);
                    return std::make_pair(e1, e2);
                });
            } else if (t == 64) {
                run_pipe("w4a16_xmx", t, kOracleRelL2Limit, w4a16_col0, [&]() {
                    sycl::event e1 = launch_transpose_x_bf16(q, d_x.data(), d_x_rm.data(), k, t, ts);
                    sycl::event e2 = launch_q4_g64_w4a16_xmx<64, 64, 4, 4>(
                        q, d_codes.data(), d_scales.data(), d_x_rm.data(), d_out.data(), n, k, t, ts);
                    return std::make_pair(e1, e2);
                });
                run_pipe("w4a8_sycl", t, kOracleRelL2LimitA8, w4a8_sycl_col0, [&]() {
                    sycl::event e1 = launch_quant_x_bf16_to_i8<64>(q, d_x.data(), d_x_i8.data(),
                                                                   d_x_sc.data(), k, t, ts);
                    sycl::event e2 = launch_q4_g64_w4a8_sycl<64, 64, 4, 4>(
                        q, d_codes.data(), d_scales.data(), d_x_i8.data(), d_x_sc.data(),
                        d_out.data(), n, k, t, ts);
                    return std::make_pair(e1, e2);
                });
                run_pipe("w4a8_esimd_s4", t, kOracleRelL2LimitA8, w4a8_esimd_col0, [&]() {
                    sycl::event e1 = launch_quant_x_bf16_to_i8<64>(q, d_x.data(), d_x_i8.data(),
                                                                   d_x_sc.data(), k, t, ts);
                    sycl::event e2 = launch_q4_g64_w4a8_esimd<4, 4, 2, 1>(
                        q, d_codes.data(), d_scales.data(), d_x_i8.data(), d_x_sc.data(),
                        d_out.data(), n, k, t, ts);
                    return std::make_pair(e1, e2);
                });
            } else if (t == 256) {
                run_pipe("w4a16_xmx", t, kOracleRelL2Limit, w4a16_col0, [&]() {
                    sycl::event e1 = launch_transpose_x_bf16(q, d_x.data(), d_x_rm.data(), k, t, ts);
                    sycl::event e2 = launch_q4_g64_w4a16_xmx<32, 256, 2, 8>(
                        q, d_codes.data(), d_scales.data(), d_x_rm.data(), d_out.data(), n, k, t, ts);
                    return std::make_pair(e1, e2);
                });
                run_pipe("w4a8_sycl", t, kOracleRelL2LimitA8, w4a8_sycl_col0, [&]() {
                    sycl::event e1 = launch_quant_x_bf16_to_i8<64>(q, d_x.data(), d_x_i8.data(),
                                                                   d_x_sc.data(), k, t, ts);
                    sycl::event e2 = launch_q4_g64_w4a8_sycl<32, 256, 2, 8>(
                        q, d_codes.data(), d_scales.data(), d_x_i8.data(), d_x_sc.data(),
                        d_out.data(), n, k, t, ts);
                    return std::make_pair(e1, e2);
                });
                run_pipe("w4a8_esimd_s4", t, kOracleRelL2LimitA8, w4a8_esimd_col0, [&]() {
                    sycl::event e1 = launch_quant_x_bf16_to_i8<64>(q, d_x.data(), d_x_i8.data(),
                                                                   d_x_sc.data(), k, t, ts);
                    sycl::event e2 = launch_q4_g64_w4a8_esimd<2, 8, 2, 2>(
                        q, d_codes.data(), d_scales.data(), d_x_i8.data(), d_x_sc.data(),
                        d_out.data(), n, k, t, ts);
                    return std::make_pair(e1, e2);
                });
            }
        }
    }
    return all_ok;
}

bool run_u4z8_g16_shape_race(sycl::queue& q, const char* name, int n, int k, std::uint32_t seed,
                             const Options& opt, std::vector<RaceRow>& all_rows) {
    constexpr int kTokenCounts[6] = {1, 4, 8, 16, 64, 256};
    constexpr int kMaxT           = 256;

    std::printf("\n--- Building & uploading U4Z8_G16_FP16 %s [%d, %d] (PackedU4G16, 0.625 B/param) ---\n",
                name, n, k);
    const U4Z8G16HostFixture host_w = make_u4z8_g16_fixture(n, k, seed);
    const auto h_x                  = make_activations_bf16(k, kMaxT, static_cast<std::uint32_t>(n + k));

    const int max_stride = padded_t_stride(kMaxT);
    DeviceBuf<std::uint8_t> d_codes(q, host_w.codes.size());
    DeviceBuf<sycl::half> d_scales(q, host_w.scales.size());
    DeviceBuf<std::uint16_t> d_x(q, h_x.size());
    DeviceBuf<bf16> d_x_rm(q, static_cast<std::size_t>(k) * static_cast<std::size_t>(max_stride));
    DeviceBuf<std::int8_t> d_x_i8(q, static_cast<std::size_t>(k) * static_cast<std::size_t>(max_stride));
    DeviceBuf<float> d_x_sc32(q, static_cast<std::size_t>(k / 32) * static_cast<std::size_t>(max_stride));
    DeviceBuf<std::uint16_t> d_out(q, static_cast<std::size_t>(n) * kMaxT);

    q.memcpy(d_codes.data(), host_w.codes.data(), d_codes.bytes()).wait_and_throw();
    q.memcpy(d_scales.data(), host_w.scales.data(), d_scales.bytes()).wait_and_throw();
    q.memcpy(d_x.data(), h_x.data(), d_x.bytes()).wait_and_throw();

    const std::size_t weight_bytes = host_w.codes.size() + host_w.scales.size() * sizeof(std::uint16_t);
    const int shape_warmup         = (n >= 100000) ? std::min(opt.warmup, 4) : opt.warmup;
    const int shape_iters          = (n >= 100000) ? std::min(opt.iters, 12) : opt.iters;

    bool all_ok = true;
    std::vector<std::uint16_t> gemv_col0, w4a16_col0, w4a8_sycl_col0;

    print_race_table_header();

    auto finalize = [&](const char* kname, int t, double rel_limit,
                        std::vector<std::uint16_t>& col0_ref, const TimingStats& st) {
        const std::size_t act_bytes =
            (static_cast<std::size_t>(k) + static_cast<std::size_t>(n)) *
            static_cast<std::size_t>(t) * sizeof(std::uint16_t);
        const double total_bytes = static_cast<double>(weight_bytes + act_bytes);
        const double ops = 2.0 * static_cast<double>(n) * static_cast<double>(k) *
                           static_cast<double>(t);
        RaceRow row;
        row.shape_name  = name;
        row.fmt         = "U4Z8_G16";
        row.n           = n;
        row.k           = k;
        row.t           = t;
        row.kernel_name = kname;
        row.med_ms      = st.median_ns * 1e-6;
        row.gbs         = total_bytes / st.median_ns;
        row.pct_608     = row.gbs / kNominalMemoryGbs * 100.0;
        row.tflops      = ops / (st.median_ns * 1e3);
        if (opt.verify_oracle) {
            std::vector<std::uint16_t> col0;
            row.rel_l2 = evaluate_fp64_oracle(q, host_w, h_x, d_out, t, col0);
            if (col0_ref.empty()) {
                col0_ref = std::move(col0);
            } else {
                const Col0Diff diff = compare_col0(col0_ref, col0);
                row.col0_diff_cnt   = diff.differing_words;
                row.col0_max_xor    = diff.max_xor_bits;
            }
            row.pass = std::isfinite(row.rel_l2) && (row.rel_l2 < rel_limit) &&
                       (row.col0_diff_cnt == 0);
            if (!row.pass) all_ok = false;
        }
        print_race_row(row);
        all_rows.push_back(row);
    };

    auto run_single = [&](const char* kname, int t, double rel_limit,
                          std::vector<std::uint16_t>& col0_ref, auto&& fn) {
        q.memset(d_out.data(), 0, static_cast<std::size_t>(n) * static_cast<std::size_t>(t) * 2)
            .wait_and_throw();
        finalize(kname, t, rel_limit, col0_ref, benchmark_kernel(q, shape_warmup, shape_iters, fn));
    };

    auto run_pipe = [&](const char* kname, int t, double rel_limit,
                        std::vector<std::uint16_t>& col0_ref, auto&& pair_fn) {
        q.memset(d_out.data(), 0, static_cast<std::size_t>(n) * static_cast<std::size_t>(t) * 2)
            .wait_and_throw();
        finalize(kname, t, rel_limit, col0_ref,
                 benchmark_pipeline(q, shape_warmup, shape_iters, pair_fn));
    };

    for (int t : kTokenCounts) {
        if (t == 1) {
            run_single("gemv_alu", t, kOracleRelL2Limit, gemv_col0, [&]() {
                return launch_u4z8_g16_alu_gemv<1>(q, d_codes.data(), d_scales.data(), d_x.data(),
                                                   d_out.data(), n, k, t);
            });
        } else if (t == 4) {
            run_single("gemv_alu", t, kOracleRelL2Limit, gemv_col0, [&]() {
                return launch_u4z8_g16_alu_gemv<4>(q, d_codes.data(), d_scales.data(), d_x.data(),
                                                   d_out.data(), n, k, t);
            });
        } else if (t == 8) {
            run_single("gemv_alu", t, kOracleRelL2Limit, gemv_col0, [&]() {
                return launch_u4z8_g16_alu_gemv<8>(q, d_codes.data(), d_scales.data(), d_x.data(),
                                                   d_out.data(), n, k, t);
            });
        }

        if (t >= 8) {
            const int ts = padded_t_stride(t);
            if (t <= 16) {
                run_pipe("w4a16_xmx", t, kOracleRelL2Limit, w4a16_col0, [&]() {
                    sycl::event e1 = launch_transpose_x_bf16(q, d_x.data(), d_x_rm.data(), k, t, ts);
                    sycl::event e2 = launch_u4z8_g16_w4a16_xmx<64, 16, 8, 1>(
                        q, d_codes.data(), d_scales.data(), d_x_rm.data(), d_out.data(), n, k, t, ts);
                    return std::make_pair(e1, e2);
                });
                run_pipe("w4a8_sycl", t, kOracleRelL2LimitA8, w4a8_sycl_col0, [&]() {
                    sycl::event e1 = launch_quant_x_bf16_to_i8<32>(q, d_x.data(), d_x_i8.data(),
                                                                   d_x_sc32.data(), k, t, ts);
                    sycl::event e2 = launch_u4z8_g16_w4a8_sycl<64, 16, 8, 1>(
                        q, d_codes.data(), d_scales.data(), d_x_i8.data(), d_x_sc32.data(),
                        d_out.data(), n, k, t, ts);
                    return std::make_pair(e1, e2);
                });
            } else if (t == 64) {
                run_pipe("w4a16_xmx", t, kOracleRelL2Limit, w4a16_col0, [&]() {
                    sycl::event e1 = launch_transpose_x_bf16(q, d_x.data(), d_x_rm.data(), k, t, ts);
                    sycl::event e2 = launch_u4z8_g16_w4a16_xmx<64, 64, 4, 4>(
                        q, d_codes.data(), d_scales.data(), d_x_rm.data(), d_out.data(), n, k, t, ts);
                    return std::make_pair(e1, e2);
                });
                run_pipe("w4a8_sycl", t, kOracleRelL2LimitA8, w4a8_sycl_col0, [&]() {
                    sycl::event e1 = launch_quant_x_bf16_to_i8<32>(q, d_x.data(), d_x_i8.data(),
                                                                   d_x_sc32.data(), k, t, ts);
                    sycl::event e2 = launch_u4z8_g16_w4a8_sycl<64, 64, 4, 4>(
                        q, d_codes.data(), d_scales.data(), d_x_i8.data(), d_x_sc32.data(),
                        d_out.data(), n, k, t, ts);
                    return std::make_pair(e1, e2);
                });
            } else if (t == 256) {
                run_pipe("w4a16_xmx", t, kOracleRelL2Limit, w4a16_col0, [&]() {
                    sycl::event e1 = launch_transpose_x_bf16(q, d_x.data(), d_x_rm.data(), k, t, ts);
                    sycl::event e2 = launch_u4z8_g16_w4a16_xmx<32, 256, 2, 8>(
                        q, d_codes.data(), d_scales.data(), d_x_rm.data(), d_out.data(), n, k, t, ts);
                    return std::make_pair(e1, e2);
                });
                run_pipe("w4a8_sycl", t, kOracleRelL2LimitA8, w4a8_sycl_col0, [&]() {
                    sycl::event e1 = launch_quant_x_bf16_to_i8<32>(q, d_x.data(), d_x_i8.data(),
                                                                   d_x_sc32.data(), k, t, ts);
                    sycl::event e2 = launch_u4z8_g16_w4a8_sycl<32, 256, 2, 8>(
                        q, d_codes.data(), d_scales.data(), d_x_i8.data(), d_x_sc32.data(),
                        d_out.data(), n, k, t, ts);
                    return std::make_pair(e1, e2);
                });
            }
        }
    }
    return all_ok;
}

bool run_q8_g32_shape_race(sycl::queue& q, const char* name, int n, int k, std::uint32_t seed,
                           const Options& opt, std::vector<RaceRow>& all_rows) {
    constexpr int kTokenCounts[6] = {1, 4, 8, 16, 64, 256};
    constexpr int kMaxT           = 256;

    std::printf("\n--- Building & uploading Q8_G32_FP16 %s [%d, %d] (RowSplit, 1.0625 B/param) ---\n",
                name, n, k);
    const Q8G32HostFixture host_w = make_q8_g32_fixture(n, k, seed);
    const auto h_x                = make_activations_bf16(k, kMaxT, static_cast<std::uint32_t>(n + k));

    const int max_stride = padded_t_stride(kMaxT);
    DeviceBuf<std::int8_t> d_codes(q, host_w.codes.size());
    DeviceBuf<sycl::half> d_scales(q, host_w.scales.size());
    DeviceBuf<std::uint16_t> d_x(q, h_x.size());
    DeviceBuf<std::int8_t> d_x_i8(q, static_cast<std::size_t>(k) * static_cast<std::size_t>(max_stride));
    DeviceBuf<float> d_x_sc32(q, static_cast<std::size_t>(k / 32) * static_cast<std::size_t>(max_stride));
    DeviceBuf<std::uint16_t> d_out(q, static_cast<std::size_t>(n) * kMaxT);

    q.memcpy(d_codes.data(), host_w.codes.data(), d_codes.bytes()).wait_and_throw();
    q.memcpy(d_scales.data(), host_w.scales.data(), d_scales.bytes()).wait_and_throw();
    q.memcpy(d_x.data(), h_x.data(), d_x.bytes()).wait_and_throw();

    const std::size_t weight_bytes = host_w.codes.size() + host_w.scales.size() * sizeof(std::uint16_t);
    const int shape_warmup         = (n >= 100000) ? std::min(opt.warmup, 4) : opt.warmup;
    const int shape_iters          = (n >= 100000) ? std::min(opt.iters, 12) : opt.iters;

    bool all_ok = true;
    std::vector<std::uint16_t> gemv_col0, w8a8_sycl_col0, w8a8_esimd_col0;

    print_race_table_header();

    auto finalize = [&](const char* kname, int t, double rel_limit,
                        std::vector<std::uint16_t>& col0_ref, const TimingStats& st) {
        const std::size_t act_bytes =
            (static_cast<std::size_t>(k) + static_cast<std::size_t>(n)) *
            static_cast<std::size_t>(t) * sizeof(std::uint16_t);
        const double total_bytes = static_cast<double>(weight_bytes + act_bytes);
        const double ops = 2.0 * static_cast<double>(n) * static_cast<double>(k) *
                           static_cast<double>(t);
        RaceRow row;
        row.shape_name  = name;
        row.fmt         = "Q8_G32";
        row.n           = n;
        row.k           = k;
        row.t           = t;
        row.kernel_name = kname;
        row.med_ms      = st.median_ns * 1e-6;
        row.gbs         = total_bytes / st.median_ns;
        row.pct_608     = row.gbs / kNominalMemoryGbs * 100.0;
        row.tflops      = ops / (st.median_ns * 1e3);
        if (opt.verify_oracle) {
            std::vector<std::uint16_t> col0;
            row.rel_l2 = evaluate_fp64_oracle(q, host_w, h_x, d_out, t, col0);
            if (col0_ref.empty()) {
                col0_ref = std::move(col0);
            } else {
                const Col0Diff diff = compare_col0(col0_ref, col0);
                row.col0_diff_cnt   = diff.differing_words;
                row.col0_max_xor    = diff.max_xor_bits;
            }
            row.pass = std::isfinite(row.rel_l2) && (row.rel_l2 < rel_limit) &&
                       (row.col0_diff_cnt == 0);
            if (!row.pass) all_ok = false;
        }
        print_race_row(row);
        all_rows.push_back(row);
    };

    auto run_single = [&](const char* kname, int t, double rel_limit,
                          std::vector<std::uint16_t>& col0_ref, auto&& fn) {
        q.memset(d_out.data(), 0, static_cast<std::size_t>(n) * static_cast<std::size_t>(t) * 2)
            .wait_and_throw();
        finalize(kname, t, rel_limit, col0_ref, benchmark_kernel(q, shape_warmup, shape_iters, fn));
    };

    auto run_pipe = [&](const char* kname, int t, double rel_limit,
                        std::vector<std::uint16_t>& col0_ref, auto&& pair_fn) {
        q.memset(d_out.data(), 0, static_cast<std::size_t>(n) * static_cast<std::size_t>(t) * 2)
            .wait_and_throw();
        finalize(kname, t, rel_limit, col0_ref,
                 benchmark_pipeline(q, shape_warmup, shape_iters, pair_fn));
    };

    for (int t : kTokenCounts) {
        if (t == 1) {
            run_single("gemv_alu", t, kOracleRelL2Limit, gemv_col0, [&]() {
                return launch_q8_g32_alu_gemv<1>(q, d_codes.data(), d_scales.data(), d_x.data(),
                                                 d_out.data(), n, k, t);
            });
        } else if (t == 4) {
            run_single("gemv_alu", t, kOracleRelL2Limit, gemv_col0, [&]() {
                return launch_q8_g32_alu_gemv<4>(q, d_codes.data(), d_scales.data(), d_x.data(),
                                                 d_out.data(), n, k, t);
            });
        } else if (t == 8) {
            run_single("gemv_alu", t, kOracleRelL2Limit, gemv_col0, [&]() {
                return launch_q8_g32_alu_gemv<8>(q, d_codes.data(), d_scales.data(), d_x.data(),
                                                 d_out.data(), n, k, t);
            });
        }

        if (t >= 8) {
            const int ts = padded_t_stride(t);
            if (t <= 16) {
                run_pipe("w8a8_sycl", t, kOracleRelL2LimitA8, w8a8_sycl_col0, [&]() {
                    sycl::event e1 = launch_quant_x_bf16_to_i8<32>(q, d_x.data(), d_x_i8.data(),
                                                                   d_x_sc32.data(), k, t, ts);
                    sycl::event e2 = launch_q8_g32_w8a8_sycl<64, 16, 8, 1>(
                        q, d_codes.data(), d_scales.data(), d_x_i8.data(), d_x_sc32.data(),
                        d_out.data(), n, k, t, ts);
                    return std::make_pair(e1, e2);
                });
                run_pipe("w8a8_esimd_s8", t, kOracleRelL2LimitA8, w8a8_esimd_col0, [&]() {
                    sycl::event e1 = launch_quant_x_bf16_to_i8<32>(q, d_x.data(), d_x_i8.data(),
                                                                   d_x_sc32.data(), k, t, ts);
                    sycl::event e2 = launch_q8_g32_w8a8_esimd<8, 1, 2, 1>(
                        q, d_codes.data(), d_scales.data(), d_x_i8.data(), d_x_sc32.data(),
                        d_out.data(), n, k, t, ts);
                    return std::make_pair(e1, e2);
                });
            } else if (t == 64) {
                run_pipe("w8a8_sycl", t, kOracleRelL2LimitA8, w8a8_sycl_col0, [&]() {
                    sycl::event e1 = launch_quant_x_bf16_to_i8<32>(q, d_x.data(), d_x_i8.data(),
                                                                   d_x_sc32.data(), k, t, ts);
                    sycl::event e2 = launch_q8_g32_w8a8_sycl<64, 64, 4, 4>(
                        q, d_codes.data(), d_scales.data(), d_x_i8.data(), d_x_sc32.data(),
                        d_out.data(), n, k, t, ts);
                    return std::make_pair(e1, e2);
                });
                run_pipe("w8a8_esimd_s8", t, kOracleRelL2LimitA8, w8a8_esimd_col0, [&]() {
                    sycl::event e1 = launch_quant_x_bf16_to_i8<32>(q, d_x.data(), d_x_i8.data(),
                                                                   d_x_sc32.data(), k, t, ts);
                    sycl::event e2 = launch_q8_g32_w8a8_esimd<4, 4, 2, 1>(
                        q, d_codes.data(), d_scales.data(), d_x_i8.data(), d_x_sc32.data(),
                        d_out.data(), n, k, t, ts);
                    return std::make_pair(e1, e2);
                });
            } else if (t == 256) {
                run_pipe("w8a8_sycl", t, kOracleRelL2LimitA8, w8a8_sycl_col0, [&]() {
                    sycl::event e1 = launch_quant_x_bf16_to_i8<32>(q, d_x.data(), d_x_i8.data(),
                                                                   d_x_sc32.data(), k, t, ts);
                    sycl::event e2 = launch_q8_g32_w8a8_sycl<64, 128, 4, 4>(
                        q, d_codes.data(), d_scales.data(), d_x_i8.data(), d_x_sc32.data(),
                        d_out.data(), n, k, t, ts);
                    return std::make_pair(e1, e2);
                });
                run_pipe("w8a8_esimd_s8", t, kOracleRelL2LimitA8, w8a8_esimd_col0, [&]() {
                    sycl::event e1 = launch_quant_x_bf16_to_i8<32>(q, d_x.data(), d_x_i8.data(),
                                                                   d_x_sc32.data(), k, t, ts);
                    sycl::event e2 = launch_q8_g32_w8a8_esimd<2, 8, 2, 2>(
                        q, d_codes.data(), d_scales.data(), d_x_i8.data(), d_x_sc32.data(),
                        d_out.data(), n, k, t, ts);
                    return std::make_pair(e1, e2);
                });
            }
        }
    }
    return all_ok;
}

} // namespace

int main(int argc, char** argv) {
    try {
        const Options opt = parse_options(argc, argv);

        // Verify exact branchless E2M1/E4M3FN/FP16/Q4/U4Z8 codecs against FP64 oracle before GPU work.
        verify_codecs_self_test();

        const sycl::device dev = select_b70_device(opt.device_index);

        // Prefer in-order + enable_profiling queue for exact GPU event timestamps.
        sycl::queue q(dev, sycl::property_list{sycl::property::queue::in_order{},
                                               sycl::property::queue::enable_profiling{}});

        DeviceProbeInfo probe;
        if (section_enabled(opt, "probe")) {
            probe = run_device_probe(dev);
        } else {
            const auto max_cu      = dev.get_info<sycl::info::device::max_compute_units>();
            probe.max_compute_units = max_cu;
            probe.xe_cores_est =
                (max_cu >= 128u) ? (max_cu / 8u) : std::max<std::size_t>(1, max_cu);
            probe.local_mem_bytes = dev.get_info<sycl::info::device::local_mem_size>();
            for (auto sz : dev.get_info<sycl::info::device::sub_group_sizes>()) {
                if (sz == 16) probe.supports_sg16 = true;
            }
            probe.supports_bf16_xmx_8x16x16 = true;
            probe.supports_int8_xmx_8x16x32 = true;
        }

        if (section_enabled(opt, "bw")) {
            run_gddr6_bandwidth(q, probe, opt);
        }

        if (section_enabled(opt, "xmx")) {
            run_xmx_peak_bf16(q, probe, opt);
            run_xmx_peak_int8(q, probe, opt);
            run_xmx_peak_esimd_int4(q, probe, opt);
        }

        bool all_verified = true;
        std::vector<RaceRow> s4_rows;
        std::vector<RaceRow> s5_rows;

        if (section_enabled(opt, "nvfp4") || section_enabled(opt, "bf16")) {
            std::printf("\n========================================================================\n");
            std::printf("SECTION 4: Muse Glimmer NVFP4_MUL & BF16 Prototype Kernel Race\n");
            std::printf("========================================================================\n");
            if (!probe.supports_sg16) {
                std::printf("SKIP: Device does not report sub-group size 16.\n");
            } else {
                if (section_enabled(opt, "nvfp4")) {
                    all_verified &= run_nvfp4_shape_race(q, "qkvg", 8704, 6656, 441u, opt, s4_rows);
                    all_verified &=
                        run_nvfp4_shape_race(q, "gate_up", 39936, 6656, 442u, opt, s4_rows);
                    all_verified &=
                        run_nvfp4_shape_race(q, "down", 6656, 19968, 443u, opt, s4_rows);
                    all_verified &=
                        run_nvfp4_shape_race(q, "lm_head", 202112, 6656, 444u, opt, s4_rows);
                }
                if (section_enabled(opt, "bf16")) {
                    all_verified &= run_bf16_lm_head_race(q, opt, s4_rows);
                }
                print_winner_summary("SECTION 4 SUMMARY: Winning Kernel per (Shape, Format, T)",
                                     s4_rows);
            }
        }

        if (section_enabled(opt, "int")) {
            std::printf("\n========================================================================\n");
            std::printf("SECTION 5: Muse Glimmer Xe2-Native Integer Formats (Q4_G64, U4Z8_G16, Q8_G32)\n");
            std::printf("========================================================================\n");
            if (!probe.supports_sg16) {
                std::printf("SKIP: Device does not report sub-group size 16.\n");
            } else {
                struct ShapeSpec {
                    const char* name;
                    int n;
                    int k;
                    std::uint32_t seed;
                };
                const ShapeSpec kShapes[4] = {
                    {"qkvg", 8704, 6656, 541u},
                    {"gate_up", 39936, 6656, 542u},
                    {"down", 6656, 19968, 543u},
                    {"lm_head", 202112, 6656, 544u},
                };
                for (const auto& s : kShapes) {
                    all_verified &=
                        run_q4_g64_shape_race(q, s.name, s.n, s.k, s.seed, opt, s5_rows);
                    all_verified &=
                        run_u4z8_g16_shape_race(q, s.name, s.n, s.k, s.seed + 100u, opt, s5_rows);
                    all_verified &=
                        run_q8_g32_shape_race(q, s.name, s.n, s.k, s.seed + 200u, opt, s5_rows);
                }
                print_winner_summary("SECTION 5 SUMMARY: Winning Kernel per (Shape, Int Format, T)",
                                     s5_rows);
            }
        }

        if (!all_verified) {
            std::fprintf(stderr, "\nERROR: One or more oracle or col-0 invariance checks FAILED.\n");
            return EXIT_FAILURE;
        }
        std::printf("\nAll enabled sections completed successfully.\n");
        return EXIT_SUCCESS;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "SYCL exception: %s\n", e.what());
        return EXIT_FAILURE;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Error: %s\n", e.what());
        return EXIT_FAILURE;
    }
}
