#include "cuda_fixture.h"
#include "ninfer/ops/candidate_logprobs.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

constexpr ReductionCriterion kFp32Criterion{
    /*relative_l2=*/2.0e-5,
    /*gross_absolute=*/2.0e-4,
    /*gross_relative_to_max_reference=*/0.0,
};

struct Case {
    std::string label;
    std::int32_t physical_rows = 0;
    std::int32_t valid_rows    = 0;
    std::int32_t columns       = 0;
    std::int32_t top           = 0;
    std::vector<std::uint16_t> logits;
    std::vector<std::int32_t> sampled;
    std::vector<std::int32_t> candidates;
    bool per_column_mask = false;
    std::vector<std::int32_t> allowed; // empty: unconstrained
};

std::vector<std::uint16_t> make_logits(std::int32_t physical_rows, std::int32_t valid_rows,
                                       std::int32_t columns, std::uint32_t salt) {
    std::vector<std::uint16_t> logits(static_cast<std::size_t>(physical_rows) * columns);
    for (std::int32_t column = 0; column < columns; ++column) {
        const std::size_t base = static_cast<std::size_t>(column) * physical_rows;
        for (std::int32_t row = 0; row < valid_rows; ++row) {
            const std::uint32_t mixed = static_cast<std::uint32_t>(row) * 1664525u +
                                        static_cast<std::uint32_t>(column + 1) * 1013904223u + salt;
            const float value = -24.0f + static_cast<float>(mixed % 6144u) * (1.0f / 128.0f);
            logits[base + static_cast<std::size_t>(row)] = f32_to_bf16(value);
        }
        // Physical padding must not participate: make it the largest value present.
        for (std::int32_t row = valid_rows; row < physical_rows; ++row) {
            logits[base + static_cast<std::size_t>(row)] = f32_to_bf16(96.0f);
        }
    }
    return logits;
}

bool allowed_row(const Case& c, std::int32_t column, std::int32_t row) {
    const auto& allowed = c.allowed;
    if (allowed.empty()) { return true; }
    const std::size_t offset = c.per_column_mask ? column * ((c.valid_rows + 31) / 32) : 0;
    return ((static_cast<std::uint32_t>(allowed[offset + static_cast<std::size_t>(row) / 32U]) >>
             (static_cast<std::uint32_t>(row) % 32U)) &
            1U) != 0U;
}

struct ColumnNorm {
    double raw_max    = -std::numeric_limits<double>::infinity();
    double masked_max = -std::numeric_limits<double>::infinity();
    double raw_lse    = 0.0;
    double masked_lse = 0.0;
};

ColumnNorm oracle_norm(const Case& c, std::int32_t column) {
    const std::size_t base = static_cast<std::size_t>(column) * c.physical_rows;
    ColumnNorm n;
    for (std::int32_t row = 0; row < c.valid_rows; ++row) {
        const double value = bf16_to_f32(c.logits[base + row]);
        n.raw_max          = std::max(n.raw_max, value);
        if (allowed_row(c, column, row)) { n.masked_max = std::max(n.masked_max, value); }
    }
    double raw_sum = 0.0, masked_sum = 0.0;
    for (std::int32_t row = 0; row < c.valid_rows; ++row) {
        const double value = bf16_to_f32(c.logits[base + row]);
        raw_sum += std::exp(value - n.raw_max);
        if (allowed_row(c, column, row)) { masked_sum += std::exp(value - n.masked_max); }
    }
    n.raw_lse    = n.raw_max + std::log(raw_sum);
    n.masked_lse = n.masked_max + std::log(masked_sum);
    return n;
}

// Independent FP64 evaluation of both normalisations for one id.
void oracle(const Case& c, std::int32_t column, const ColumnNorm& norm, std::int32_t id,
            double& raw, double& masked) {
    const std::size_t base = static_cast<std::size_t>(column) * c.physical_rows;
    const double value     = bf16_to_f32(c.logits[base + id]);
    raw                    = value - norm.raw_lse;
    masked                 = allowed_row(c, column, id) ? value - norm.masked_lse
                                                        : -std::numeric_limits<double>::infinity();
}

void oracle_top(const Case& c, std::int32_t column, const ColumnNorm& norm,
                std::vector<std::int32_t>& ids, std::vector<double>& raw,
                std::vector<double>& masked) {
    const std::size_t base = static_cast<std::size_t>(column) * c.physical_rows;
    struct Candidate {
        std::int32_t id;
        float logit;
    };
    std::vector<Candidate> allowed_candidates;
    for (std::int32_t row = 0; row < c.valid_rows; ++row) {
        if (allowed_row(c, column, row)) {
            allowed_candidates.push_back(
                Candidate{.id = row, .logit = bf16_to_f32(c.logits[base + row])});
        }
    }
    const auto better = [](const Candidate& a, const Candidate& b) {
        return a.logit != b.logit ? a.logit > b.logit : a.id < b.id;
    };
    const std::size_t count =
        std::min(allowed_candidates.size(), static_cast<std::size_t>(c.top));
    std::partial_sort(allowed_candidates.begin(),
                      allowed_candidates.begin() + static_cast<std::ptrdiff_t>(count),
                      allowed_candidates.end(), better);
    ids.assign(static_cast<std::size_t>(c.top), -1);
    raw.assign(static_cast<std::size_t>(c.top), -std::numeric_limits<double>::infinity());
    masked.assign(static_cast<std::size_t>(c.top), -std::numeric_limits<double>::infinity());
    for (std::size_t k = 0; k < count; ++k) {
        ids[k] = allowed_candidates[k].id;
        oracle(c, column, norm, ids[k], raw[k], masked[k]);
    }
}

std::vector<double> fp32_as_double(const void* device, std::size_t count) {
    const auto values = from_device<float>(device, count);
    return {values.begin(), values.end()};
}

// -inf entries are compared exactly and removed before the reduction criterion.
int verify_with_infinities(const std::string& label, std::vector<double> actual,
                           std::vector<double> expected) {
    int failures = 0;
    std::vector<double> finite_actual, finite_expected;
    for (std::size_t i = 0; i < expected.size(); ++i) {
        if (std::isinf(expected[i])) {
            if (!(std::isinf(actual[i]) && actual[i] < 0.0)) {
                std::cerr << label << ": element " << i << " expected -inf, got " << actual[i]
                          << '\n';
                ++failures;
            }
            continue;
        }
        finite_actual.push_back(actual[i]);
        finite_expected.push_back(expected[i]);
    }
    if (!finite_expected.empty()) {
        failures += verify_reduction(label, finite_actual, finite_expected, kFp32Criterion);
    }
    return failures;
}

int run_case(const Case& c) {
    const std::size_t columns    = static_cast<std::size_t>(c.columns);
    const std::size_t candidates = c.candidates.size();
    const std::size_t top        = static_cast<std::size_t>(c.top);
    std::vector<double> expected_sampled(2 * columns);
    std::vector<double> expected_candidates(2 * candidates * columns);
    std::vector<std::int32_t> expected_top_ids(top * columns, -1);
    std::vector<double> expected_top(2 * top * columns, -std::numeric_limits<double>::infinity());
    for (std::int32_t column = 0; column < c.columns; ++column) {
        const ColumnNorm norm = oracle_norm(c, column);
        oracle(c, column, norm, c.sampled[static_cast<std::size_t>(column)],
               expected_sampled[static_cast<std::size_t>(column)],
               expected_sampled[columns + static_cast<std::size_t>(column)]);
        for (std::size_t n = 0; n < candidates; ++n) {
            oracle(c, column, norm, c.candidates[n],
                   expected_candidates[n * columns + static_cast<std::size_t>(column)],
                   expected_candidates[candidates * columns + n * columns +
                                       static_cast<std::size_t>(column)]);
        }
        if (top != 0) {
            std::vector<std::int32_t> col_ids;
            std::vector<double> col_raw, col_masked;
            oracle_top(c, column, norm, col_ids, col_raw, col_masked);
            for (std::size_t k = 0; k < top; ++k) {
                expected_top_ids[k * columns + static_cast<std::size_t>(column)] = col_ids[k];
                expected_top[k * columns + static_cast<std::size_t>(column)]     = col_raw[k];
                expected_top[top * columns + k * columns + static_cast<std::size_t>(column)] =
                    col_masked[k];
            }
        }
    }

    GuardedDeviceBuffer device_logits(c.logits.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_sampled(columns * sizeof(std::int32_t));
    GuardedDeviceBuffer device_candidates(std::max<std::size_t>(candidates, 1) *
                                          sizeof(std::int32_t));
    GuardedDeviceBuffer device_allowed(std::max<std::size_t>(c.allowed.size(), 1) *
                                       sizeof(std::int32_t));
    GuardedDeviceBuffer device_sampled_out(2 * columns * sizeof(float));
    GuardedDeviceBuffer device_candidates_out(std::max<std::size_t>(2 * candidates * columns, 1) *
                                              sizeof(float));
    GuardedDeviceBuffer device_top_ids_out(std::max<std::size_t>(top * columns, 1) *
                                           sizeof(std::int32_t));
    GuardedDeviceBuffer device_top_out(std::max<std::size_t>(2 * top * columns, 1) * sizeof(float));
    device_logits.copy_from_host(c.logits.data(), device_logits.bytes());
    device_sampled.copy_from_host(c.sampled.data(), columns * sizeof(std::int32_t));
    if (candidates != 0) {
        device_candidates.copy_from_host(c.candidates.data(), candidates * sizeof(std::int32_t));
    }
    if (!c.allowed.empty()) {
        device_allowed.copy_from_host(c.allowed.data(), c.allowed.size() * sizeof(std::int32_t));
    }
    device_sampled_out.fill(0xcd);
    device_candidates_out.fill(0xcd);
    device_top_ids_out.fill(0xcd);
    device_top_out.fill(0xcd);

    Tensor logits(device_logits.span(), DType::BF16, {c.physical_rows, c.columns});
    Tensor sampled(device_sampled.span(), DType::I32, {c.columns});
    Tensor sampled_out(device_sampled_out.span(), DType::FP32, {c.columns, 2});
    std::optional<Tensor> candidate_ids, candidates_out, allowed, top_ids_out, top_out;
    if (candidates != 0) {
        candidate_ids.emplace(
            device_candidates.span(), DType::I32,
            std::initializer_list<std::int32_t>{static_cast<std::int32_t>(candidates)});
        candidates_out.emplace(device_candidates_out.span(), DType::FP32,
                               std::initializer_list<std::int32_t>{
                                   c.columns, static_cast<std::int32_t>(candidates), 2});
    }
    if (top != 0) {
        top_ids_out.emplace(device_top_ids_out.span(), DType::I32,
                            std::initializer_list<std::int32_t>{c.columns, c.top});
        top_out.emplace(device_top_out.span(), DType::FP32,
                        std::initializer_list<std::int32_t>{c.columns, c.top, 2});
    }
    if (!c.allowed.empty()) {
        if (c.per_column_mask) {
            allowed.emplace(
                device_allowed.span(), DType::I32,
                std::initializer_list<std::int32_t>{(c.valid_rows + 31) / 32, c.columns});
        } else {
            allowed.emplace(
                device_allowed.span(), DType::I32,
                std::initializer_list<std::int32_t>{static_cast<std::int32_t>(c.allowed.size())});
        }
    }
    ops::candidate_logprobs(logits, c.valid_rows, sampled,
                            candidate_ids ? &*candidate_ids : nullptr,
                            allowed ? &*allowed : nullptr, sampled_out,
                            candidates_out ? &*candidates_out : nullptr, ninfer::test::cuda_environment().default_execution,
                            top_ids_out ? &*top_ids_out : nullptr, top_out ? &*top_out : nullptr);
    cuda_synchronize();

    int failures = verify_with_infinities(c.label + " sampled",
                                          fp32_as_double(device_sampled_out.data(), 2 * columns),
                                          expected_sampled);
    if (candidates != 0) {
        failures += verify_with_infinities(
            c.label + " candidates",
            fp32_as_double(device_candidates_out.data(), 2 * candidates * columns),
            expected_candidates);
    }
    if (top != 0) {
        failures += verify_exact(
            (c.label + " top_ids").c_str(),
            from_device<std::int32_t>(device_top_ids_out.data(), top * columns), expected_top_ids);
        failures += verify_with_infinities(
            c.label + " top", fp32_as_double(device_top_out.data(), 2 * top * columns),
            expected_top);
    }
    failures +=
        verify_exact((c.label + " preserves logits").c_str(),
                     from_device<std::uint16_t>(device_logits.data(), c.logits.size()), c.logits);
    failures += device_logits.verify_guards(c.label + " logits guards");
    failures += device_sampled_out.verify_guards(c.label + " sampled guards");
    failures += device_candidates_out.verify_guards(c.label + " candidates guards");
    failures += device_top_ids_out.verify_guards(c.label + " top_ids guards");
    failures += device_top_out.verify_guards(c.label + " top guards");
    return failures;
}

Case make_case(const std::string& label, std::int32_t physical_rows, std::int32_t valid_rows,
               std::int32_t columns, std::int32_t candidates, bool masked, std::uint32_t salt,
               std::int32_t top = 0) {
    Case c;
    c.label         = label;
    c.physical_rows = physical_rows;
    c.valid_rows    = valid_rows;
    c.columns       = columns;
    c.top           = top;
    c.logits        = make_logits(physical_rows, valid_rows, columns, salt);
    for (std::int32_t column = 0; column < columns; ++column) {
        c.sampled.push_back(
            static_cast<std::int32_t>((static_cast<std::uint64_t>(column + 1) * 7919u + salt) %
                                      static_cast<std::uint32_t>(valid_rows)));
    }
    for (std::int32_t n = 0; n < candidates; ++n) {
        c.candidates.push_back(
            static_cast<std::int32_t>((static_cast<std::uint64_t>(n + 3) * 104729u + salt) %
                                      static_cast<std::uint32_t>(valid_rows)));
    }
    if (masked) {
        // Allow every third row, plus half the candidates and every sampled token, so the
        // masked normaliser, the -inf branch, and the allowed-candidate branch all occur.
        c.allowed.assign(static_cast<std::size_t>((valid_rows + 31) / 32), 0);
        const auto allow = [&](std::int32_t row) {
            c.allowed[static_cast<std::size_t>(row) / 32U] |=
                static_cast<std::int32_t>(1U << (static_cast<std::uint32_t>(row) % 32U));
        };
        for (std::int32_t row = 0; row < valid_rows; row += 3) { allow(row); }
        for (const std::int32_t id : c.sampled) { allow(id); }
        for (std::size_t n = 0; n < c.candidates.size(); n += 2) { allow(c.candidates[n]); }
    }
    return c;
}

template <class Function>
int expect_invalid(const char* label, Function&& function) {
    try {
        function();
    } catch (const std::invalid_argument&) { return 0; } catch (const std::exception& error) {
        std::cerr << label << ": expected invalid_argument, got " << error.what() << '\n';
        return 1;
    }
    std::cerr << label << ": expected invalid_argument\n";
    return 1;
}

int run_validation_cases() {
    DeviceBuffer logits_data(ninfer::test::cuda_environment().context.device(), 64 * 2 * sizeof(std::uint16_t));
    DeviceBuffer ids_data(ninfer::test::cuda_environment().context.device(), 4 * sizeof(std::int32_t));
    DeviceBuffer mask_data(ninfer::test::cuda_environment().context.device(), 2 * sizeof(std::int32_t));
    DeviceBuffer out_data(ninfer::test::cuda_environment().context.device(), 2 * 4 * 2 * sizeof(float));
    DeviceBuffer top_ids_data(ninfer::test::cuda_environment().context.device(), 2 * 5 * sizeof(std::int32_t));
    DeviceBuffer top_out_data(ninfer::test::cuda_environment().context.device(), 2 * 5 * 2 * sizeof(float));
    Tensor logits(logits_data.span(), DType::BF16, {64, 2});
    Tensor sampled(ids_data.span(), DType::I32, {2});
    Tensor candidates(ids_data.span(), DType::I32, {4});
    Tensor allowed(mask_data.span(), DType::I32, {2});
    Tensor sampled_out(out_data.span(), DType::FP32, {2, 2});
    Tensor candidates_out(static_cast<float*>(out_data.data()) + 4, out_data.device(), DType::FP32, {2, 4, 2});
    Tensor top_ids_out(top_ids_data.span(), DType::I32, {2, 5});
    Tensor top_out(top_out_data.span(), DType::FP32, {2, 5, 2});
    int failures = 0;
    failures += expect_invalid("rejects valid_rows=0", [&] {
        ops::candidate_logprobs(logits, 0, sampled, &candidates, nullptr, sampled_out,
                                &candidates_out, ninfer::test::cuda_environment().default_execution);
    });
    failures += expect_invalid("rejects candidates without output", [&] {
        ops::candidate_logprobs(logits, 64, sampled, &candidates, nullptr, sampled_out, nullptr, ninfer::test::cuda_environment().default_execution);
    });
    failures += expect_invalid("rejects a mask that does not cover the rows", [&] {
        Tensor short_mask(mask_data.span(), DType::I32, {1});
        ops::candidate_logprobs(logits, 64, sampled, &candidates, &short_mask, sampled_out,
                                &candidates_out, ninfer::test::cuda_environment().default_execution);
    });
    failures += expect_invalid("rejects sampled_out shape", [&] {
        Tensor wrong(out_data.span(), DType::FP32, {2});
        ops::candidate_logprobs(logits, 64, sampled, nullptr, nullptr, wrong, nullptr, ninfer::test::cuda_environment().default_execution);
    });
    failures += expect_invalid("rejects output aliasing an input", [&] {
        Tensor alias(logits_data.span(), DType::FP32, {2, 2});
        ops::candidate_logprobs(logits, 64, sampled, nullptr, nullptr, alias, nullptr, ninfer::test::cuda_environment().default_execution);
    });
    failures += expect_invalid("rejects top_ids_out without top_out", [&] {
        ops::candidate_logprobs(logits, 64, sampled, nullptr, nullptr, sampled_out, nullptr, ninfer::test::cuda_environment().default_execution, &top_ids_out, nullptr);
    });
    failures += expect_invalid("rejects top_ids_out K > 20", [&] {
        DeviceBuffer wide_ids(ninfer::test::cuda_environment().context.device(), 2 * 21 * sizeof(std::int32_t));
        DeviceBuffer wide_out(ninfer::test::cuda_environment().context.device(), 2 * 21 * 2 * sizeof(float));
        Tensor bad_ids(wide_ids.span(), DType::I32, {2, 21});
        Tensor bad_out(wide_out.span(), DType::FP32, {2, 21, 2});
        ops::candidate_logprobs(logits, 64, sampled, nullptr, nullptr, sampled_out, nullptr, ninfer::test::cuda_environment().default_execution, &bad_ids, &bad_out);
    });
    return failures;
}

} // namespace

int main() try {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    int failures = 0;
    failures += run_case(make_case("small unconstrained", 64, 50, 3, 4, false, 1));
    failures += run_case(make_case("small masked", 64, 50, 3, 4, true, 2));
    failures += run_case(make_case("sampled only", 1024, 1000, 5, 0, true, 3));
    failures += run_case(make_case("small top-5 unconstrained", 64, 50, 3, 4, false, 11, 5));
    failures += run_case(make_case("small top-20 masked", 64, 50, 3, 4, true, 12, 20));
    {
        // Fewer allowed tokens than K: only 2 tokens are allowed while top=5 is requested.
        Case sparse    = make_case("sparse mask top-5", 64, 50, 2, 0, false, 19, 5);
        sparse.allowed = {(1 << 3) | (1 << 17), 0};
        sparse.sampled = {3, 17};
        failures += run_case(sparse);
    }
    failures += run_case(make_case("vocabulary unconstrained", 248320, 248077, 2, 77, false, 4));
    failures += run_case(make_case("vocabulary masked", 248320, 248077, 6, 20, true, 5));
    failures +=
        run_case(make_case("vocabulary top-5 unconstrained", 248320, 248077, 6, 0, false, 6, 5));
    failures +=
        run_case(make_case("vocabulary top-20 masked", 248320, 248077, 6, 4, true, 7, 20));
    failures += run_case(make_case("muse glimmer systemone 1024-candidate box", 202112, 202048, 2,
                                   1024, true, 23, 20));
    for (const auto rows : {50, 248077}) {
        Case c            = make_case("per-column grammar", rows + 7, rows, 6, 20, false, 17, 5);
        c.per_column_mask = true;
        const auto words  = (rows + 31) / 32;
        c.allowed.assign(words * c.columns, 0);
        for (int column = 0; column < c.columns; ++column) {
            for (int token = column; token < rows; token += 7) {
                c.allowed[column * words + token / 32] |=
                    static_cast<std::int32_t>(1U << (token % 32));
            }
        }
        failures += run_case(c);
    }
    failures += run_validation_cases();
    if (failures != 0) {
        std::cerr << "candidate_logprobs: " << failures << " failure(s)\n";
        return 1;
    }
    std::cout << "OK candidate_logprobs\n";
    return 0;
} catch (const std::exception& error) {

    std::cerr << "candidate_logprobs: " << error.what() << '\n';
    return 1;
}
