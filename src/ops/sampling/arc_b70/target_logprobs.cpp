#include "core/sycl_interop.h"
#include "ninfer/ops/target_logprobs.h"
#include "ops/common/host/operands.h"
#include "ops/common/numeric/math.h"
#include "ops/sampling/arc_b70/common.h"

#include <sycl/sycl.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

using namespace arc_b70_sampling;
namespace operand = common::operand;

constexpr std::int32_t kMaximumTargetLogprobSlots = 256;
constexpr int kBlockSize                          = 256; // 16 SG16s
constexpr int kNumSgs                             = kBlockSize / kSubGroupSize;
constexpr int kStatsTile                          = 8192;
constexpr int kColumnSlab                         = 65535;

int stats_partials(int rows) noexcept { return (rows - 1) / kStatsTile + 1; }

void require_rank_two(const Tensor& tensor, const char* label) {
    if (tensor.ne[0] <= 0 || tensor.ne[1] <= 0 || tensor.ne[2] != 1 || tensor.ne[3] != 1) {
        throw std::invalid_argument(std::string("target_logprobs: ") + label +
                                    " must be rank-2 with positive dimensions");
    }
}

std::int32_t target_slots(const Tensor& tensor, std::int32_t columns, const char* label) {
    if (tensor.ne[2] == 1 && tensor.ne[3] == 1) {
        if (tensor.ne[0] == columns && tensor.ne[1] == 1) { return 1; }
        if (tensor.ne[1] == columns && tensor.ne[0] >= 1 &&
            tensor.ne[0] <= kMaximumTargetLogprobSlots) {
            return tensor.ne[0];
        }
    }
    throw std::invalid_argument(std::string("target_logprobs: ") + label +
                                " must have shape [columns] or [T,columns] with T<=256");
}

void require_accessible(const Tensor& tensor, std::size_t alignment, const char* label) {
    if (!tensor.is_contiguous()) {
        throw std::invalid_argument(std::string("target_logprobs: ") + label +
                                    " must be contiguous");
    }
    if (tensor.data == nullptr) {
        throw std::invalid_argument(std::string("target_logprobs: ") + label +
                                    " data must be non-null");
    }
    if ((reinterpret_cast<std::uintptr_t>(tensor.data) & (alignment - 1)) != 0) {
        throw std::invalid_argument(std::string("target_logprobs: ") + label +
                                    " data is not naturally aligned");
    }
}

bool overlaps(const Tensor& lhs, const Tensor& rhs) {
    const auto lhs_begin = reinterpret_cast<std::uintptr_t>(lhs.data);
    const auto rhs_begin = reinterpret_cast<std::uintptr_t>(rhs.data);
    if (lhs_begin <= rhs_begin) { return rhs_begin - lhs_begin < lhs.bytes(); }
    return lhs_begin - rhs_begin < rhs.bytes();
}

template <bool Final>
void launch_merge_stats(sycl::queue& q, const float* input, float* output, int pieces,
                        std::int64_t piece_stride, std::int64_t column_stride, int columns) {
    constexpr int kSgsPerGroup = 8;
    constexpr int kThreads     = kSgsPerGroup * kSubGroupSize; // 128
    const int groups           = common::div_up(columns, kSgsPerGroup);

    q.parallel_for(
        sycl::nd_range<1>(sycl::range<1>(static_cast<std::size_t>(groups) * kThreads),
                          sycl::range<1>(kThreads)),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(kSubGroupSize)]] {
            const auto sg   = item.get_sub_group();
            const int sg_id = static_cast<int>(sg.get_group_linear_id());
            const int lane  = static_cast<int>(sg.get_local_linear_id());
            const int col   = static_cast<int>(item.get_group_linear_id()) * kSgsPerGroup + sg_id;
            if (col >= columns) return;

            const auto* in = input + static_cast<std::int64_t>(col) * column_stride;
            float maximum  = -std::numeric_limits<float>::infinity();
            for (int i = lane; i < pieces; i += kSubGroupSize) {
                const float v = in[static_cast<std::int64_t>(i) * piece_stride];
                if (v > maximum) maximum = v;
            }
            maximum = sycl::reduce_over_group(sg, maximum, sycl::maximum<float>{});

            float sum    = 0.0f;
            float target = 0.0f;
            for (int i = lane; i < pieces; i += kSubGroupSize) {
                const auto* part = in + static_cast<std::int64_t>(i) * piece_stride;
                if (part[1] > 0.0f) sum += part[1] * sycl::exp(part[0] - maximum);
                target += part[2];
            }
            sum    = sycl::reduce_over_group(sg, sum, sycl::plus<float>{});
            target = sycl::reduce_over_group(sg, target, sycl::plus<float>{});

            if (lane == 0) {
                if constexpr (Final) {
                    output[col] = target - maximum - sycl::log(sum);
                } else {
                    output[static_cast<std::int64_t>(col) * 3]     = maximum;
                    output[static_cast<std::int64_t>(col) * 3 + 1] = sum;
                    output[static_cast<std::int64_t>(col) * 3 + 2] = target;
                }
            }
        });
}

template <int BlockSize>
void launch_target_logprobs(sycl::queue& q, const std::uint16_t* logits_ptr,
                            const std::int32_t* targets_ptr, std::int32_t valid_rows,
                            std::int32_t physical_rows, std::int32_t columns, std::int32_t slots,
                            float* out_ptr) {
    constexpr int kLocalSgs = BlockSize / kSubGroupSize;
    q.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<float, 1> slm_max(sycl::range<1>(kLocalSgs), cgh);
        sycl::local_accessor<float, 1> slm_sum(sycl::range<1>(kLocalSgs), cgh);
        sycl::local_accessor<float, 1> slm_norm(sycl::range<1>(2), cgh);

        cgh.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(static_cast<std::size_t>(columns) * BlockSize),
                              sycl::range<1>(BlockSize)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(kSubGroupSize)]] {
                const std::int32_t column = static_cast<std::int32_t>(item.get_group_linear_id());
                const int tid             = static_cast<int>(item.get_local_linear_id());
                const std::int64_t base   = static_cast<std::int64_t>(column) * physical_rows;
                const auto* col_logits    = logits_ptr + base;
                const bool aligned16 = (reinterpret_cast<std::uintptr_t>(col_logits) & 15u) == 0u;

                SoftmaxMass mass;
                for (std::int32_t chunk_base = tid * 8; chunk_base < valid_rows;
                     chunk_base += BlockSize * 8) {
                    const int avail = valid_rows - chunk_base;
                    std::uint16_t vals[8];
                    load_bf16x8(col_logits + chunk_base, avail, aligned16, vals);
                    const int n_elem = avail < 8 ? avail : 8;
                    float fvals[8];
                    for (int j = 0; j < n_elem; ++j) fvals[j] = bf16_bits_to_f32(vals[j]);
                    mass.add_unit_vec8(fvals, n_elem);
                }

                mass = block_softmax_mass<BlockSize>(
                    item, mass, 1.0f, slm_max.get_multi_ptr<sycl::access::decorated::no>().get(),
                    slm_sum.get_multi_ptr<sycl::access::decorated::no>().get());
                if (tid == 0) {
                    slm_norm[0] = mass.maximum;
                    slm_norm[1] = sycl::log(mass.sum);
                }
                sycl::group_barrier(item.get_group());

                if (tid < slots) {
                    const std::int64_t slot =
                        static_cast<std::int64_t>(column) * slots + static_cast<std::int64_t>(tid);
                    const float target = bf16_bits_to_f32(col_logits[targets_ptr[slot]]);
                    out_ptr[slot]      = target - slm_norm[0] - slm_norm[1];
                }
            });
    });
}

} // namespace

void target_logprobs(const Tensor& logits, const Tensor& target_ids, std::int32_t valid_rows,
                     Tensor& output, CudaExecutionView execution) {
    operand::device(logits.device, execution.device(), "target_logprobs", "logits");
    operand::device(target_ids.device, execution.device(), "target_logprobs", "target ids");
    operand::device(output.device, execution.device(), "target_logprobs", "output");
    if (logits.dtype != DType::BF16) {
        throw std::invalid_argument("target_logprobs: logits must be BF16");
    }
    if (target_ids.dtype != DType::I32) {
        throw std::invalid_argument("target_logprobs: target_ids must be I32");
    }
    if (output.dtype != DType::FP32) {
        throw std::invalid_argument("target_logprobs: output must be FP32");
    }

    require_rank_two(logits, "logits");
    const std::int32_t physical_rows = logits.ne[0];
    const std::int32_t columns       = logits.ne[1];
    const std::int32_t slots         = target_slots(target_ids, columns, "target_ids");
    if (target_slots(output, columns, "output") != slots || output.ne[0] != target_ids.ne[0]) {
        throw std::invalid_argument("target_logprobs: output shape must equal target_ids shape");
    }
    if (valid_rows <= 0 || valid_rows > physical_rows) {
        throw std::invalid_argument("target_logprobs: valid_rows must be in [1, physical_rows]");
    }

    (void)logits.bytes();
    (void)target_ids.bytes();
    (void)output.bytes();
    require_accessible(logits, alignof(std::uint16_t), "logits");
    require_accessible(target_ids, alignof(std::int32_t), "target_ids");
    require_accessible(output, alignof(float), "output");
    if (overlaps(output, logits) || overlaps(output, target_ids)) {
        throw std::invalid_argument("target_logprobs: output must not overlap either input");
    }

    const auto* logits_ptr  = static_cast<const std::uint16_t*>(logits.data);
    const auto* targets_ptr = static_cast<const std::int32_t*>(target_ids.data);
    auto* out_ptr           = static_cast<float*>(output.data);

    sycl::queue& q = sycl_detail::queue_from(execution);
    if (columns <= 32) {
        launch_target_logprobs<1024>(q, logits_ptr, targets_ptr, valid_rows, physical_rows, columns,
                                     slots, out_ptr);
    } else {
        launch_target_logprobs<256>(q, logits_ptr, targets_ptr, valid_rows, physical_rows, columns,
                                    slots, out_ptr);
    }
}

std::size_t vocabulary_logprob_stats_workspace_capacity_bytes(std::int32_t physical_rows,
                                                              std::int32_t max_columns) {
    if (physical_rows <= 0 || max_columns <= 0) {
        throw std::invalid_argument("vocabulary_logprob_stats: invalid profile");
    }
    return physical_rows <= kStatsTile
               ? 0u
               : static_cast<std::size_t>(stats_partials(physical_rows)) *
                     static_cast<std::size_t>(std::min(max_columns, kColumnSlab)) * 3u * 4u;
}

void vocabulary_logprob_stats(const Tensor& logits, const Tensor& target_ids,
                              std::int32_t token_begin, std::int32_t token_domain, Tensor& stats,
                              MemoryArena& workspace, CudaExecutionView execution) {
    constexpr const char* op = "vocabulary_logprob_stats";
    const int rows = logits.ne[0], cols = logits.ne[1];
    const auto bytes = vocabulary_logprob_stats_workspace_capacity_bytes(rows, cols);
    if (token_begin < 0 || token_domain <= 0) {
        throw std::invalid_argument("vocabulary_logprob_stats: invalid domain");
    }
    operand::tensor(logits, DType::BF16, {rows, cols}, 2, op, "logits", execution.device());
    operand::tensor(target_ids, DType::I32, {cols}, 4, op, "targets", execution.device());
    operand::tensor(stats, DType::FP32, {3, cols}, 4, op, "stats", execution.device());
    operand::device(workspace.device(), execution.device(), op, "workspace");
    for (const auto* input : {&logits, &target_ids}) {
        operand::disjoint(operand::range(stats, op), operand::range(*input, op), op);
    }

    auto scope     = workspace.scope();
    float* output  = static_cast<float*>(stats.data);
    float* partial = output;
    if (bytes != 0u) {
        const auto scratch = workspace.alloc_bytes(bytes);
        const auto range   = operand::range(scratch.data, scratch.bytes, op);
        for (const auto* input : {&logits, &target_ids, static_cast<const Tensor*>(&stats)}) {
            operand::disjoint(range, operand::range(*input, op), op);
        }
        partial = static_cast<float*>(scratch.data);
    }

    const int pieces = stats_partials(rows);
    const int live   = std::max(0, std::min(rows, token_domain - token_begin));
    sycl::queue& q   = sycl_detail::queue_from(execution);
    const auto* logits_base  = static_cast<const std::uint16_t*>(logits.data);
    const auto* targets_base = static_cast<const std::int32_t*>(target_ids.data);

    for (std::int64_t first = 0; first < cols; first += kColumnSlab) {
        const int width = static_cast<int>(std::min<std::int64_t>(cols - first, kColumnSlab));
        float* result   = output + first * 3;
        float* tiles    = pieces == 1 ? result : partial;
        const auto* slab_logits  = logits_base + first * rows;
        const auto* slab_targets = targets_base + first;
        const std::size_t total_groups =
            static_cast<std::size_t>(width) * static_cast<std::size_t>(pieces);

        q.submit([&](sycl::handler& cgh) {
            sycl::local_accessor<float, 1> slm_max(sycl::range<1>(kNumSgs), cgh);
            sycl::local_accessor<float, 1> slm_sum(sycl::range<1>(kNumSgs), cgh);

            cgh.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(total_groups * kBlockSize),
                                  sycl::range<1>(kBlockSize)),
                [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(kSubGroupSize)]] {
                    const int gid   = static_cast<int>(item.get_group_linear_id());
                    const int col   = gid / pieces;
                    const int piece = gid - col * pieces;
                    const int tid   = static_cast<int>(item.get_local_linear_id());
                    const int start = piece * kStatsTile;
                    const auto base = static_cast<std::int64_t>(col) * rows;
                    const int avail_tile =
                        live > start ? std::min(kStatsTile, live - start) : 0;
                    const auto* tile_logits = slab_logits + base + start;
                    const bool aligned16 =
                        (reinterpret_cast<std::uintptr_t>(tile_logits) & 15u) == 0u;

                    SoftmaxMass mass;
                    for (int chunk_base = tid * 8; chunk_base < avail_tile;
                         chunk_base += kBlockSize * 8) {
                        const int avail = avail_tile - chunk_base;
                        std::uint16_t vals[8];
                        load_bf16x8(tile_logits + chunk_base, avail, aligned16, vals);
                        const int n_elem = avail < 8 ? avail : 8;
                        float fvals[8];
                        for (int j = 0; j < n_elem; ++j) fvals[j] = bf16_bits_to_f32(vals[j]);
                        mass.add_unit_vec8(fvals, n_elem);
                    }

                    mass = block_softmax_mass<kBlockSize>(
                        item, mass, 1.0f,
                        slm_max.get_multi_ptr<sycl::access::decorated::no>().get(),
                        slm_sum.get_multi_ptr<sycl::access::decorated::no>().get());

                    if (tid == 0) {
                        const auto out    = (static_cast<std::int64_t>(col) * pieces + piece) * 3;
                        const auto target = static_cast<std::int64_t>(slab_targets[col]) - token_begin;
                        tiles[out]        = mass.maximum;
                        tiles[out + 1]    = mass.sum;
                        tiles[out + 2]    = (target >= start &&
                                             target < static_cast<std::int64_t>(start) + kStatsTile &&
                                             target < live)
                                                ? bf16_bits_to_f32(slab_logits[base + target])
                                                : 0.0f;
                    }
                });
        });

        if (pieces > 1) {
            launch_merge_stats<false>(q, tiles, result, pieces, 3,
                                      static_cast<std::int64_t>(pieces) * 3, width);
        }
    }
}

void target_logprobs_from_stats(const Tensor& stats, Tensor& output, CudaExecutionView execution) {
    constexpr const char* op = "target_logprobs_from_stats";
    const int cols = stats.ne[1], ranks = stats.ne[2];
    if (cols <= 0 || ranks < 1 || ranks > 16) {
        throw std::invalid_argument("target_logprobs_from_stats: invalid C/R");
    }
    operand::tensor(stats, DType::FP32, {3, cols, ranks}, 4, op, "stats", execution.device());
    operand::tensor(output, DType::FP32, {cols}, 4, op, "output", execution.device());
    operand::disjoint(operand::range(stats, op), operand::range(output, op), op);

    sycl::queue& q = sycl_detail::queue_from(execution);
    launch_merge_stats<true>(q, static_cast<const float*>(stats.data),
                             static_cast<float*>(output.data), ranks,
                             static_cast<std::int64_t>(cols) * 3, 3, cols);
}

template <int BlockSize>
void launch_target_logprobs(sycl::queue& q, const std::uint16_t* logits_ptr,
                            const std::int32_t* targets_ptr, std::int32_t valid_rows,
                            std::int32_t physical_rows, std::int32_t columns, std::int32_t slots,
                            float* out_ptr) {
    constexpr int kLocalSgs = BlockSize / kSubGroupSize;
    q.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<float, 1> slm_max(sycl::range<1>(kLocalSgs), cgh);
        sycl::local_accessor<float, 1> slm_sum(sycl::range<1>(kLocalSgs), cgh);
        sycl::local_accessor<float, 1> slm_norm(sycl::range<1>(2), cgh);

        cgh.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(static_cast<std::size_t>(columns) * BlockSize),
                              sycl::range<1>(BlockSize)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(kSubGroupSize)]] {
                const std::int32_t column = static_cast<std::int32_t>(item.get_group_linear_id());
                const int tid             = static_cast<int>(item.get_local_linear_id());
                const std::int64_t base   = static_cast<std::int64_t>(column) * physical_rows;
                const auto* col_logits    = logits_ptr + base;
                const bool aligned16 = (reinterpret_cast<std::uintptr_t>(col_logits) & 15u) == 0u;

                SoftmaxMass mass;
                for (std::int32_t chunk_base = tid * 8; chunk_base < valid_rows;
                     chunk_base += BlockSize * 8) {
                    const int avail = valid_rows - chunk_base;
                    std::uint16_t vals[8];
                    load_bf16x8(col_logits + chunk_base, avail, aligned16, vals);
                    const int n_elem = avail < 8 ? avail : 8;
                    float fvals[8];
                    for (int j = 0; j < n_elem; ++j) fvals[j] = bf16_bits_to_f32(vals[j]);
                    mass.add_unit_vec8(fvals, n_elem);
                }

                mass = block_softmax_mass<BlockSize>(
                    item, mass, 1.0f, slm_max.get_multi_ptr<sycl::access::decorated::no>().get(),
                    slm_sum.get_multi_ptr<sycl::access::decorated::no>().get());
                if (tid == 0) {
                    slm_norm[0] = mass.maximum;
                    slm_norm[1] = sycl::log(mass.sum);
                }
                sycl::group_barrier(item.get_group());

                if (tid < slots) {
                    const std::int64_t slot =
                        static_cast<std::int64_t>(column) * slots + static_cast<std::int64_t>(tid);
                    const float target = bf16_bits_to_f32(col_logits[targets_ptr[slot]]);
                    out_ptr[slot]      = target - slm_norm[0] - slm_norm[1];
                }
            });
    });
}

} // namespace ninfer::ops
