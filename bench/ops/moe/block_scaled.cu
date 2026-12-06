#include "core/buffer.h"
#include "ninfer/ops/moe.h"
#include "ninfer_bench_common.h"
#include "timing.h"
#include "op_measurement.cuh"

#include <cstring>
#include <numeric>
#include <random>
#include <sstream>
#include <string>

using namespace ninfer;

namespace {
// Routed geometry selected by --geometry: H2560/I640/E512/top-10 or H2048/I512/E256/top-8.
int H = 2560, I = 640, E = 512, TopK = 10;

struct Options {
    std::vector<int> tokens{1, 2, 3, 4, 8, 16, 24, 32, 64, 128, 256, 512, 1024, 2048, 4096};
    std::string format        = "nvfp4";
    std::string shared_format = "bf16";
    std::string policy        = "allow_a4";
    std::string distribution = "all", operation = "routed", cache = "both";
    int geometry = 2560, warmup = 5, repeat = 30, shared_intermediate = 0;
};

Options parse(int argc, char** argv) {
    Options o;
    for (int a = 1; a < argc; ++a) {
        const std::string key = argv[a];
        if (key == "--help") {
            std::puts(
                "--format nvfp4|fp8 --shared-format bf16|fp8_bf16|fp8_fp32 "
                "--policy allow_a4|a16 --geometry 2560|2048 --tokens M[,M...] "
                "--distribution independent|same|mixed|all "
                "--operation routed|routed-shared|complete|route|shared "
                "--shared-intermediate 320|640 (geometry 2560) or 512 (geometry 2048) "
                "--cache cold|warm|both --warmup N --repeat N");
            std::exit(0);
        }
        if (++a == argc) { throw std::invalid_argument("missing option value"); }
        const std::string value = argv[a];
        if (key == "--format") {
            o.format = value;
        } else if (key == "--shared-format") {
            o.shared_format = value;
        } else if (key == "--policy") {
            o.policy = value;
        } else if (key == "--geometry") {
            o.geometry = std::stoi(value);
        } else if (key == "--tokens") {
            o.tokens.clear();
            std::stringstream input(value);
            std::string part;
            while (std::getline(input, part, ',')) { o.tokens.push_back(std::stoi(part)); }
        } else if (key == "--distribution") {
            o.distribution = value;
        } else if (key == "--operation") {
            o.operation = value;
        } else if (key == "--shared-intermediate") {
            o.shared_intermediate = std::stoi(value);
        } else if (key == "--cache") {
            o.cache = value;
        } else if (key == "--warmup") {
            o.warmup = std::stoi(value);
        } else if (key == "--repeat") {
            o.repeat = std::stoi(value);
        } else {
            throw std::invalid_argument("unknown option: " + key);
        }
    }
    if (o.geometry != 2560 && o.geometry != 2048) {
        throw std::invalid_argument("invalid benchmark options");
    }
    if (o.geometry == 2048) { H = 2048, I = 512, E = 256, TopK = 8; }
    if (o.shared_intermediate == 0) { o.shared_intermediate = I; }
    if ((o.format != "nvfp4" && o.format != "fp8") ||
        (o.shared_format != "bf16" && o.shared_format != "fp8_bf16" &&
         o.shared_format != "fp8_fp32") ||
        (o.policy != "allow_a4" && o.policy != "a16") || o.tokens.empty() ||
        std::any_of(o.tokens.begin(), o.tokens.end(), [](int x) { return x <= 0; }) ||
        o.warmup < 0 || o.repeat <= 0 ||
        (o.geometry == 2560 ? o.shared_intermediate != 320 && o.shared_intermediate != 640
                            : o.shared_intermediate != I) ||
        (o.distribution != "all" && o.distribution != "independent" && o.distribution != "same" &&
         o.distribution != "mixed") ||
        (o.operation != "routed" && o.operation != "routed-shared" && o.operation != "complete" &&
         o.operation != "route" && o.operation != "shared") ||
        (o.cache != "cold" && o.cache != "warm" && o.cache != "both")) {
        throw std::invalid_argument("invalid benchmark options");
    }
    return o;
}

__global__ void fill_scales(std::uint8_t* bytes, std::size_t size) {
    constexpr std::uint8_t scales[]{0x04, 0x08, 0x0b, 0x10, 0x13, 0x18, 0x1d, 0};
    for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < size;
         i += gridDim.x * blockDim.x) {
        bytes[i] = scales[(i * 13 + i / 512) % 8];
    }
}

__global__ void fill_fp8(std::uint8_t* codes, std::size_t bytes, __nv_bfloat16* scales,
                         std::size_t groups, unsigned seed) {
    for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < bytes;
         i += gridDim.x * blockDim.x) {
        unsigned code = bench::fixture::bits(i, seed) & 255;
        if ((code & 127) == 127) { --code; }
        codes[i] = code;
    }
    for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < groups;
         i += gridDim.x * blockDim.x) {
        scales[i] = __float2bfloat16_rn((1 + (i * 7 + seed) % 13) * .0000083F);
    }
}

struct Bank {
    DeviceBuffer codes, scales, divisors;
    bool fp8;
    std::size_t code_bytes, scale_bytes;

    Bank(int rows, int columns, unsigned seed, bool is_fp8)
        : codes(bench::make_buffer(std::size_t(E) * rows * columns / (is_fp8 ? 1 : 2))),
          scales(bench::make_buffer(
              std::size_t(E) * (is_fp8 ? rows / 128 * (columns / 128) * 2 : rows * columns / 16))),
          divisors(bench::make_buffer(is_fp8 ? 0 : E * 4)), fp8(is_fp8),
          code_bytes(codes.size() / E), scale_bytes(scales.size() / E) {
        if (fp8) {
            fill_fp8<<<2048, 256>>>(static_cast<std::uint8_t*>(codes.data()), codes.size(),
                                    static_cast<__nv_bfloat16*>(scales.data()), scales.size() / 2,
                                    seed);
            CUDA_CHECK(cudaGetLastError());
        } else {
            CUDA_CHECK(bench::fixture::fill_bytes(codes.data(), codes.size(), seed));
            fill_scales<<<2048, 256>>>(static_cast<std::uint8_t*>(scales.data()), scales.size());
            CUDA_CHECK(cudaGetLastError());
            std::vector<float> dw(E);
            for (int e = 0; e < E; ++e) { dw[e] = (rows == 2 * I ? 6.0F : 3.0F) + (e % 8) * .5F; }
            divisors.copy_from_host(dw.data(), divisors.size());
        }
    }

    ExpertMatrixDeviceView view() const {
        ExpertMatrixDeviceView v;
        v.codes               = static_cast<const std::byte*>(codes.data());
        v.scales              = static_cast<const std::byte*>(scales.data());
        v.code_stride         = code_bytes;
        v.scale_stride        = scale_bytes;
        v.matrix_scales       = static_cast<const float*>(divisors.data());
        v.matrix_scale_stride = fp8 ? 0 : 1;
        v.physical_count      = static_cast<std::uint32_t>(E);
        return v;
    }
};

Weight dense(const DeviceBuffer& b, int n, int k) {
    Weight w;
    w.device  = b.device();
    w.payload = w.qdata = b.data();
    w.payload_bytes     = b.size();
    w.qtype             = QType::BF16;
    w.layout            = QuantLayout::Contiguous;
    w.ndim              = 2;
    w.n = w.shape[0] = w.padded_shape[0] = n;
    w.k = w.shape[1] = w.padded_shape[1] = k;
    return w;
}

DeviceBuffer make_shared_buffer(int n, int k, unsigned seed, float limit,
                                const std::string& shared_format) {
    if (shared_format == "bf16") { return bench::make_bf16(std::size_t(n) * k, seed, -limit, limit); }
    const bool fp32_scale          = shared_format == "fp8_fp32";
    const std::size_t code_bytes   = std::size_t(n) * k;
    const std::size_t scale_off    = (code_bytes + 255) & ~std::size_t(255);
    const std::size_t word         = fp32_scale ? 4 : 2;
    std::vector<std::uint8_t> buf(scale_off + std::size_t(n) * word, 0);
    for (std::size_t i = 0; i < code_bytes; ++i) {
        unsigned code = static_cast<unsigned>(bench::fixture::bits(i, seed) & 255u);
        if ((code & 127u) == 127u) --code;
        buf[i] = static_cast<std::uint8_t>(code);
    }
    for (int r = 0; r < n; ++r) {
        const float sc = (limit / 256.0F) * (1.0F + float((r * 7 + seed) % 13) * 0.125F);
        if (fp32_scale) {
            std::memcpy(buf.data() + scale_off + std::size_t(r) * 4, &sc, 4);
        } else {
            const std::uint16_t bits = bench::f32_to_bf16(sc);
            std::memcpy(buf.data() + scale_off + std::size_t(r) * 2, &bits, 2);
        }
    }
    auto dev = bench::make_buffer(buf.size());
    dev.copy_from_host(buf.data(), buf.size());
    return dev;
}

Weight make_shared_weight(const DeviceBuffer& b, int n, int k, const std::string& shared_format) {
    if (shared_format == "bf16") { return dense(b, n, k); }
    const bool fp32_scale          = shared_format == "fp8_fp32";
    const std::uint64_t code_bytes = std::uint64_t(n) * k;
    const std::uint64_t scale_off  = (code_bytes + 255) & ~std::uint64_t(255);
    const std::uint64_t word       = fp32_scale ? 4 : 2;
    const std::uint64_t scale_bytes = std::uint64_t(n) * word;
    Weight w;
    w.device            = b.device();
    w.payload           = b.data();
    w.payload_bytes     = b.size();
    w.qdata             = b.data();
    w.scales            = static_cast<const std::byte*>(b.data()) + scale_off;
    w.qtype             = fp32_scale ? QType::FP8_E4M3FN_ROW_FP32 : QType::FP8_E4M3FN_ROW_BF16;
    w.layout            = fp32_scale ? QuantLayout::RowScaleFp32 : QuantLayout::RowScale;
    w.scale_dtype       = fp32_scale ? DType::FP32 : DType::BF16;
    w.group_size        = static_cast<std::uint32_t>(k);
    w.group             = k;
    w.ndim              = 2;
    w.n = w.shape[0] = w.padded_shape[0] = n;
    w.k = w.shape[1] = w.padded_shape[1] = k;
    w.scale_ne[0] = n;
    w.scale_ne[1] = w.scale_ne[2] = w.scale_ne[3] = 1;
    w.scale_nb[0]                                 = static_cast<std::int64_t>(word);
    w.scale_nb[1] = w.scale_nb[2] = w.scale_nb[3] = static_cast<std::int64_t>(scale_bytes);
    return w;
}

struct Fixture {
    Bank gu, down;
    const bool fp8;
    const std::string shared_format;
    DeviceBuffer control = bench::make_buffer(std::size_t(E + 1) * H * 2);
    DeviceBuffer shared_gu;
    DeviceBuffer shared_down;
    bench::L2FlushBuffer flush{256ULL << 20};
    ops::MoeWeights weights;
    ops::MoeProfile profile;

    explicit Fixture(bool is_fp8, int shared_intermediate, bool a16_only,
                     const std::string& sh_fmt = "bf16")
        : gu(2 * I, H, 811, is_fp8), down(H, I, 919, is_fp8), fp8(is_fp8), shared_format(sh_fmt),
          shared_gu(make_shared_buffer(2 * shared_intermediate, H, 991, .012F, sh_fmt)),
          shared_down(make_shared_buffer(H, shared_intermediate, 1011, .025F, sh_fmt)) {
        std::vector<std::uint16_t> router(std::size_t(E + 1) * H);
        for (int e = 0; e <= E; ++e) { router[std::size_t(e) * H + e] = bench::f32_to_bf16(2); }
        control.copy_from_host(router.data(), control.size());
        const auto activation_calibration =
            (fp8 || a16_only)
                ? ops::ExpertActivationCalibration{}
                : ops::ExpertActivationCalibration{
                      ops::ActivationCalibrationView::broadcast(
                          ops::ActivationScaleOperation::Divide, 719.7991333F),
                      ops::ActivationCalibrationView::broadcast(
                          ops::ActivationScaleOperation::Divide, 313.927002F)};
        weights         = {dense(control, E + 1, H),
                           {{gu.view(), down.view(), static_cast<std::uint32_t>(E),
                             control.device()},
                            activation_calibration},
                           {{make_shared_weight(shared_gu, 2 * shared_intermediate, H, sh_fmt)},
                            {make_shared_weight(shared_down, H, shared_intermediate, sh_fmt)}}};
        const auto type = fp8 ? QType::FP8_E4M3FN_BLOCK128X128_BF16 : QType::NVFP4;
        const auto layout =
            fp8 ? QuantLayout::BlockScaleM128K128 : QuantLayout::BlockScaleK16M128x4;
        const auto policy = fp8 ? ops::LinearPolicy::AllowA8
                                : (a16_only ? ops::LinearPolicy::A16Only
                                            : ops::LinearPolicy::AllowA4);
        profile           = {{{H, I, type, type, layout, layout, policy, policy}, E, TopK},
                             ops::swiglu_profile(weights.shared)};
        CUDA_CHECK(cudaDeviceSynchronize());
    }
};

struct Workload {
    DeviceBuffer input, output, ids, alpha, beta, scratch;
    Tensor x, y, shared;
    ops::ExpertRoutes routes;
    MemoryArena arena;
    std::size_t workspace_bytes;
    int unique;
    std::vector<int> counts;

    Workload(Fixture& f, int m, const std::string& distribution, const std::string& operation)
        : input(bench::make_buffer(std::size_t(m) * H * 2)),
          output(bench::make_buffer(std::size_t(m) * H * 2)),
          ids(bench::make_buffer(std::size_t(m) * TopK * 4)),
          alpha(bench::make_buffer(std::size_t(m) * TopK * 4)), beta(bench::make_buffer(m * 4)),
          scratch(bench::make_buffer(capacity(f.profile, m, operation))),
          x(input.span(), DType::BF16, {H, m}), y(output.span(), DType::BF16, {H, m}),
          shared(beta.span(), DType::FP32, {m}),
          routes{Tensor(ids.span(), DType::I32, {TopK, m}),
                 Tensor(alpha.span(), DType::FP32, {TopK, m})},
          arena(scratch.span()), workspace_bytes(scratch.size()), counts(E) {
        std::mt19937 rng(1729);
        std::vector<int> pool(E), selected(m * TopK);
        std::vector<std::uint16_t> values(std::size_t(m) * H);
        std::vector<float> coefficients(m * TopK), shared_coefficients(m, .5F);
        for (int t = 0; t < m; ++t) {
            std::iota(pool.begin(), pool.end(), 0);
            if (distribution == "independent") { std::shuffle(pool.begin(), pool.end(), rng); }
            if (distribution == "mixed") { std::shuffle(pool.begin() + 6, pool.end(), rng); }
            for (int h = 0; h < H; ++h) {
                values[std::size_t(t) * H + h] = bench::f32_to_bf16(
                    h < E ? -.75F
                          : bench::fixture::uniform(std::size_t(t) * H + h, 151, -.7F, .7F));
            }
            double total = 0;
            for (int j = 0; j < TopK; ++j) { total += std::exp(2 * (.75F - j / 32.F)); }
            for (int j = 0; j < TopK; ++j) {
                selected[t * TopK + j] = pool[j];
                ++counts[pool[j]];
                const float value                    = .75F - j / 32.F;
                values[std::size_t(t) * H + pool[j]] = bench::f32_to_bf16(value);
                coefficients[t * TopK + j]           = std::exp(2 * value) / total;
            }
            values[std::size_t(t) * H + E] = 0;
        }
        unique = std::count_if(counts.begin(), counts.end(), [](int n) { return n != 0; });
        input.copy_from_host(values.data(), input.size());
        ids.copy_from_host(selected.data(), ids.size());
        alpha.copy_from_host(coefficients.data(), alpha.size());
        beta.copy_from_host(shared_coefficients.data(), beta.size());
    }

    static std::size_t capacity(const ops::MoeProfile& p, int m, const std::string& operation) {
        if (operation == "complete") {
            return ops::topk_softmax_swiglu_moe_workspace_capacity_bytes(
                p, ops::ExpertSubsetKind::All, ops::MoeEpilogue::Write, m, m);
        }
        if (operation == "route") {
            return ops::topk_softmax_route_workspace_capacity_bytes({H, E, TopK}, m, m);
        }
        if (operation == "routed-shared") {
            return ops::routed_swiglu_workspace_capacity_bytes(
                p.routed, p.shared, ops::ExpertSubsetKind::All, DType::BF16,
                ops::MoeEpilogue::Write, m, m);
        }
        return ops::routed_swiglu_workspace_capacity_bytes(
            p.routed, ops::ExpertSubsetKind::All, DType::BF16, ops::MoeEpilogue::Write, m, m);
    }

    void launch(Fixture& f, const std::string& operation, CudaExecutionView cuda) {
        if (operation == "complete") {
            ops::topk_softmax_swiglu_moe(x, f.profile, f.weights, {}, ops::MoeEpilogue::Write, y,
                                         {}, arena, cuda);
        } else if (operation == "route") {
            ops::topk_softmax_route(x, {H, E, TopK}, f.weights.control, routes, shared, {}, arena,
                                    cuda);
        } else if (operation == "routed-shared") {
            ops::routed_swiglu(x, f.profile.routed, f.weights.routed, routes, {},
                               {f.weights.shared, shared}, ops::MoeEpilogue::Write, y, arena, cuda);
        } else {
            ops::routed_swiglu(x, f.profile.routed, f.weights.routed, routes, {},
                               ops::MoeEpilogue::Write, y, arena, cuda);
        }
    }
};

void measure_shared(const Options& options) {
    const int intermediate = options.shared_intermediate;
    const bool fp8         = options.format == "fp8";
    const auto type        = fp8 ? QType::FP8_E4M3FN_BLOCK128X128_BF16 : QType::NVFP4;
    const auto layout = fp8 ? QuantLayout::BlockScaleM128K128 : QuantLayout::BlockScaleK16M128x4;
    const auto policy = fp8 ? ops::LinearPolicy::AllowA8 : ops::LinearPolicy::AllowA4;
    const ops::RoutedSwiGLUProfile routed{
        {H, I, type, type, layout, layout, policy, policy}, E, TopK};
    auto gate_up =
        make_shared_buffer(2 * intermediate, H, 991, .012F, options.shared_format);
    auto down =
        make_shared_buffer(H, intermediate, 1011, .025F, options.shared_format);
    const ops::SwiGLUWeights weights{
        {make_shared_weight(gate_up, 2 * intermediate, H, options.shared_format)},
        {make_shared_weight(down, H, intermediate, options.shared_format)}};
    const auto profile   = ops::swiglu_profile(weights);
    const auto execution = bench::device_context().execution_view();
    bench::measurement::Options timing;
    timing.warmup = options.warmup;
    timing.repeat = options.repeat;
    bench::L2FlushBuffer flush(timing.flush_bytes);
    bench::measurement::Csv csv({}, "routed_profile,logical_bytes,useful_flops,logical_GBps,"
                                    "logical_TFLOps,memory_lower_bound_us,compute_lower_bound_us");
    for (int tokens : options.tokens) {
        auto input          = bench::make_bf16(std::size_t(H) * tokens, 151, -.7F, .7F);
        auto output         = bench::make_buffer(std::size_t(H) * tokens * 2);
        auto coefficients   = bench::make_f32(tokens, 103, .25F, .5F);
        const auto capacity = ops::routed_swiglu_workspace_capacity_bytes(
            routed, profile, ops::ExpertSubsetKind::None, DType::BF16, ops::MoeEpilogue::Write,
            tokens, tokens);
        auto scratch = bench::make_buffer(capacity);
        MemoryArena workspace(scratch.span());
        Tensor x(input.span(), DType::BF16, {H, tokens});
        Tensor y(output.span(), DType::BF16, {H, tokens});
        const ops::ScaledSwiGLUTerm shared{weights,
                                           Tensor(coefficients.span(), DType::FP32, {tokens})};
        const auto call = [&](CudaExecutionView cuda) {
            ops::routed_swiglu(x, routed, {}, {}, {ops::ExpertSubsetKind::None}, shared,
                               ops::MoeEpilogue::Write, y, workspace, cuda);
        };
        bench::measurement::Row row;
        row.op              = "routed_swiglu/shared";
        row.format          = options.shared_format;
        row.policy          = "a16";
        row.n               = H;
        row.k               = intermediate;
        row.tokens          = tokens;
        row.workspace_bytes = capacity;
        const auto sh_bpe   = options.shared_format == "bf16" ? 2ULL : 1ULL;
        const auto bytes    = 3ULL * sh_bpe * H * intermediate + (4ULL * H + 4) * tokens;
        const double flops  = 6.0 * H * intermediate * tokens;
        for (const auto& cache : bench::measurement::selections(options.cache, "cold", "warm")) {
            const auto result = bench::measurement::measure(
                call, [](auto) {}, flush, execution, timing, "graph", cache);
            row.workspace_peak = workspace.peak_used();
            std::ostringstream metrics;
            metrics << options.format << ',' << bytes << ',' << flops << ','
                    << bytes / (result.gpu.median_us * 1000) << ','
                    << flops / (result.gpu.median_us * 1e6) << ','
                    << bytes / (bench::kRoofline.memory_gbs * 1000) << ','
                    << flops / (bench::kRoofline.bf16_f32_tflops * 1e6);
            csv.write(row, result, "graph", cache, metrics.str());
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    try {
        const auto options = parse(argc, argv);
        if (options.operation == "shared") {
            measure_shared(options);
            return 0;
        }
        Fixture fixture(options.format == "fp8", options.shared_intermediate,
                        options.policy == "a16", options.shared_format);
        cudaStream_t stream;
        CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        const auto execution = bench::device_context().execution_view(stream);
        std::puts("format,geometry,operation,distribution,shared_intermediate,M,unique,cache,"
                  "median_us,p95_us,min_us,workspace_MiB,useful_TFLOPs,unique_weight_GBps");
        for (const std::string distribution : {"independent", "same", "mixed"}) {
            if (options.distribution != "all" && options.distribution != distribution) { continue; }
            for (int m : options.tokens) {
                Workload state(fixture, m, distribution, options.operation);
                state.launch(fixture, options.operation, execution);
                CUDA_CHECK(cudaStreamSynchronize(stream));
                bench::moe::BodyTimedGraph graph;
                graph.capture(execution,
                              [&](auto cuda) { state.launch(fixture, options.operation, cuda); });
                for (const std::string cache : {"cold", "warm"}) {
                    if (options.cache != "both" && options.cache != cache) { continue; }
                    std::vector<double> samples;
                    for (int r = -options.warmup; r < options.repeat; ++r) {
                        if (cache == "cold") { fixture.flush.evict(execution); }
                        const auto us = graph.launch_body_timed(execution);
                        if (r >= 0) { samples.push_back(us); }
                    }
                    const auto stats = bench::moe::summarize(samples);
                    double flops     = options.operation == "route" ? 2.0 * H * (E + 1) * m
                                                                    : 6.0 * H * I * TopK * m;
                    if (options.operation == "complete" || options.operation == "routed-shared") {
                        flops += 6.0 * H * options.shared_intermediate * m;
                    }
                    if (options.operation == "complete") { flops += 2.0 * H * (E + 1) * m; }
                    double bytes = options.operation == "route"
                                       ? 2.0 * H * (E + 1)
                                       : double(state.unique) *
                                             (fixture.gu.code_bytes + fixture.gu.scale_bytes +
                                              fixture.down.code_bytes + fixture.down.scale_bytes +
                                              (fixture.fp8 ? 0 : 8));
                    const double sh_bpe = options.shared_format == "bf16" ? 2.0 : 1.0;
                    if (options.operation == "complete" || options.operation == "routed-shared")
                        bytes += 3.0 * sh_bpe * H * options.shared_intermediate;
                    if (options.operation == "complete") bytes += 2.0 * H * (E + 1);
                    std::printf("%s,%d,%s,%s,%d,%d,%d,%s,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f\n",
                                options.format.c_str(), options.geometry,
                                options.operation.c_str(),
                                distribution.c_str(), options.shared_intermediate, m, state.unique,
                                cache.c_str(), stats.median_us, stats.p95_us, stats.min_us,
                                state.workspace_bytes / 1048576.0, flops / stats.median_us / 1e6,
                                bytes / stats.median_us / 1e3);
                    std::fflush(stdout);
                }
            }
        }
        CUDA_CHECK(cudaStreamDestroy(stream));
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
