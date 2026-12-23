#include "core/sycl_interop.h"
#include "ninfer/ops/candidate_logprobs.h"
#include "ops/common/host/operands.h"
#include "ops/sampling/arc_b70/common.h"

#include <sycl/sycl.hpp>

#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

using namespace arc_b70_sampling;

constexpr int kMaxTopK = 20;

[[noreturn]] void fail(const std::string& what) {
    throw std::invalid_argument("candidate_logprobs: " + what);
}

void require_accessible(const Tensor& tensor, std::size_t alignment, const char* label) {
    if (!tensor.is_contiguous()) { fail(std::string(label) + " must be contiguous"); }
    if (tensor.data == nullptr) { fail(std::string(label) + " data must be non-null"); }
    if ((reinterpret_cast<std::uintptr_t>(tensor.data) & (alignment - 1)) != 0) {
        fail(std::string(label) + " data is not naturally aligned");
    }
}

void require_shape(const Tensor& tensor, std::int32_t ne0, std::int32_t ne1, std::int32_t ne2,
                   const char* label) {
    if (tensor.ne[0] != ne0 || tensor.ne[1] != ne1 || tensor.ne[2] != ne2 || tensor.ne[3] != 1) {
        fail(std::string(label) + " has the wrong shape");
    }
}

bool overlaps(const Tensor& lhs, const Tensor& rhs) {
    const auto lhs_begin = reinterpret_cast<std::uintptr_t>(lhs.data);
    const auto rhs_begin = reinterpret_cast<std::uintptr_t>(rhs.data);
    if (lhs_begin <= rhs_begin) { return rhs_begin - lhs_begin < lhs.bytes(); }
    return lhs_begin - rhs_begin < rhs.bytes();
}

inline bool row_is_allowed(const std::int32_t* allowed, std::int32_t row) noexcept {
    if (allowed == nullptr) return true;
    const auto word = static_cast<std::uint32_t>(allowed[row >> 5]);
    return ((word >> (row & 31)) & 1u) != 0u;
}

template <bool HasMask, bool HasTopK, int BlockSize>
void launch_candidate_logprobs(sycl::queue& q, const std::uint16_t* logits,
                               std::int32_t valid_rows, std::int32_t physical_rows,
                               const std::int32_t* sampled_ids, const std::int32_t* candidate_ids,
                               std::int32_t candidates, const std::int32_t* allowed,
                               std::int32_t allowed_stride, float* sampled_out,
                               float* candidates_out, std::int32_t* top_ids_out, float* top_out,
                               std::int32_t top_k, std::int32_t columns) {
    constexpr int kNumSgs = BlockSize / kSubGroupSize;
    q.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<float, 1> slm_max(sycl::range<1>(kNumSgs), cgh);
        sycl::local_accessor<float, 1> slm_sum(sycl::range<1>(kNumSgs), cgh);
        sycl::local_accessor<float, 1> slm_norms(sycl::range<1>(2), cgh);
        sycl::local_accessor<float, 1> slm_top_vals(
            sycl::range<1>(HasTopK ? kMaxTopK * BlockSize : 1), cgh);
        sycl::local_accessor<std::int32_t, 1> slm_top_ids(
            sycl::range<1>(HasTopK ? kMaxTopK * BlockSize : 1), cgh);
        sycl::local_accessor<std::uint64_t, 1> slm_sg_keys(
            sycl::range<1>(HasTopK ? kNumSgs : 1), cgh);
        sycl::local_accessor<std::uint64_t, 1> slm_winner(sycl::range<1>(1), cgh);

        cgh.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(static_cast<std::size_t>(columns) * BlockSize),
                              sycl::range<1>(BlockSize)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(kSubGroupSize)]] {
                const std::int32_t column = static_cast<std::int32_t>(item.get_group_linear_id());
                const int tid             = static_cast<int>(item.get_local_linear_id());
                const auto group          = item.get_group();
                const auto sg             = item.get_sub_group();
                const int sg_id           = static_cast<int>(sg.get_group_linear_id());
                const int lane            = static_cast<int>(sg.get_local_linear_id());

                const std::int32_t* col_allowed =
                    HasMask ? (allowed + static_cast<std::int64_t>(column) * allowed_stride)
                            : nullptr;
                const auto* col_mask_u32 =
                    reinterpret_cast<const std::uint32_t*>(col_allowed);
                const std::int64_t base  = static_cast<std::int64_t>(column) * physical_rows;
                const auto* col_logits   = logits + base;
                const bool aligned16     = (reinterpret_cast<std::uintptr_t>(col_logits) & 15u) == 0u;

                SoftmaxMass raw_mass;
                SoftmaxMass masked_mass;
                std::int32_t local_count = 0;
                float kth_val            = -std::numeric_limits<float>::infinity();

                // Single-pass coalesced 16-byte (8x BF16) scan over [0, valid_rows).
                // Each thread visits row indices in strictly ascending order so strict '>'
                // preserves ascending token-ID tie-breaking.
                for (std::int32_t chunk_base = tid * 8; chunk_base < valid_rows;
                     chunk_base += BlockSize * 8) {
                    const int avail = valid_rows - chunk_base;
                    std::uint16_t vals[8];
                    load_bf16x8(col_logits + chunk_base, avail, aligned16, vals);
                    const int n_elem = avail < 8 ? avail : 8;
                    float fvals[8];
                    for (int j = 0; j < n_elem; ++j) fvals[j] = bf16_bits_to_f32(vals[j]);

                    raw_mass.add_unit_vec8(fvals, n_elem);

                    std::uint32_t mask_bits = (n_elem == 8) ? 0xffu : ((1u << n_elem) - 1u);
                    if constexpr (HasMask) {
                        mask_bits = load_mask8(col_mask_u32, chunk_base, avail);
                        masked_mass.add_unit_vec8_masked(fvals, n_elem, mask_bits);
                    }

                    if constexpr (HasTopK) {
                        for (int j = 0; j < n_elem; ++j) {
                            if ((mask_bits & (1u << j)) != 0u) {
                                const float value = fvals[j];
                                if (local_count < top_k || value > kth_val) {
                                    std::int32_t pos =
                                        local_count < top_k ? local_count++ : (top_k - 1);
                                    while (pos > 0 &&
                                           value > slm_top_vals[(pos - 1) * BlockSize + tid]) {
                                        slm_top_vals[pos * BlockSize + tid] =
                                            slm_top_vals[(pos - 1) * BlockSize + tid];
                                        slm_top_ids[pos * BlockSize + tid] =
                                            slm_top_ids[(pos - 1) * BlockSize + tid];
                                        --pos;
                                    }
                                    slm_top_vals[pos * BlockSize + tid] = value;
                                    slm_top_ids[pos * BlockSize + tid]  = chunk_base + j;
                                    kth_val = slm_top_vals[(local_count - 1) * BlockSize + tid];
                                }
                            }
                        }
                    }
                }

                float* max_ptr = slm_max.get_multi_ptr<sycl::access::decorated::no>().get();
                float* sum_ptr = slm_sum.get_multi_ptr<sycl::access::decorated::no>().get();

                raw_mass = block_softmax_mass<BlockSize>(item, raw_mass, 1.0f, max_ptr, sum_ptr);
                if (tid == 0) {
                    const float norm = raw_mass.maximum + sycl::log(raw_mass.sum);
                    slm_norms[0]     = norm;
                    if constexpr (!HasMask) { slm_norms[1] = norm; }
                }
                sycl::group_barrier(group);

                if constexpr (HasMask) {
                    masked_mass =
                        block_softmax_mass<BlockSize>(item, masked_mass, 1.0f, max_ptr, sum_ptr);
                    if (tid == 0) {
                        slm_norms[1] = masked_mass.sum > 0.0f
                                           ? (masked_mass.maximum + sycl::log(masked_mass.sum))
                                           : std::numeric_limits<float>::quiet_NaN();
                    }
                    sycl::group_barrier(group);
                }

                const float raw_normaliser    = slm_norms[0];
                const float masked_normaliser = slm_norms[1];
                const auto resolve            = [&](std::int32_t id, float& raw, float& masked) {
                    const float value = bf16_bits_to_f32(col_logits[id]);
                    raw               = value - raw_normaliser;
                    if constexpr (HasMask) {
                        masked = row_is_allowed(col_allowed, id)
                                     ? (value - masked_normaliser)
                                     : -std::numeric_limits<float>::infinity();
                    } else {
                        masked = raw;
                    }
                };

                if (tid == 0) {
                    resolve(sampled_ids[column], sampled_out[column],
                            sampled_out[columns + column]);
                }
                for (std::int32_t n = tid; n < candidates; n += BlockSize) {
                    const std::int64_t slot = static_cast<std::int64_t>(n) * columns + column;
                    resolve(candidate_ids[n], candidates_out[slot],
                            candidates_out[static_cast<std::int64_t>(candidates) * columns + slot]);
                }

                if constexpr (HasTopK) {
                    std::int32_t head = 0;
                    for (std::int32_t k = 0; k < top_k; ++k) {
                        const std::uint64_t key =
                            head < local_count
                                ? score_id_order_key(slm_top_vals[head * BlockSize + tid],
                                                     slm_top_ids[head * BlockSize + tid])
                                : 0ull;
                        std::uint64_t best =
                            sycl::reduce_over_group(sg, key, sycl::maximum<std::uint64_t>{});
                        if (lane == 0) slm_sg_keys[sg_id] = best;
                        sycl::group_barrier(group);
                        if (sg_id == 0) {
                            best = 0ull;
                            for (int i = lane; i < kNumSgs; i += kSubGroupSize) {
                                if (slm_sg_keys[i] > best) best = slm_sg_keys[i];
                            }
                            best = sycl::reduce_over_group(sg, best, sycl::maximum<std::uint64_t>{});
                            if (lane == 0) {
                                slm_winner[0] = best;
                                const std::int64_t slot =
                                    static_cast<std::int64_t>(k) * columns + column;
                                if (best != 0ull) {
                                    const std::int32_t win_id = id_from_order_key(best);
                                    const float win_val       = score_from_order_key(best);
                                    top_ids_out[slot]         = win_id;
                                    top_out[slot]             = win_val - raw_normaliser;
                                    top_out[static_cast<std::int64_t>(top_k) * columns + slot] =
                                        win_val - masked_normaliser;
                                } else {
                                    for (std::int32_t rem = k; rem < top_k; ++rem) {
                                        const std::int64_t rslot =
                                            static_cast<std::int64_t>(rem) * columns + column;
                                        top_ids_out[rslot] = -1;
                                        top_out[rslot]     = -std::numeric_limits<float>::infinity();
                                        top_out[static_cast<std::int64_t>(top_k) * columns + rslot] =
                                            -std::numeric_limits<float>::infinity();
                                    }
                                }
                            }
                        }
                        sycl::group_barrier(group);
                        const std::uint64_t winner = slm_winner[0];
                        if (winner == 0ull) break;
                        const std::int32_t winner_id = id_from_order_key(winner);
                        if (head < local_count && slm_top_ids[head * BlockSize + tid] == winner_id) {
                            ++head;
                        }
                    }
                }
            });
    });
}

} // namespace

void candidate_logprobs(const Tensor& logits, std::int32_t valid_rows, const Tensor& sampled_ids,
                        const Tensor* candidate_ids, const Tensor* allowed, Tensor& sampled_out,
                        Tensor* candidates_out, CudaExecutionView execution, Tensor* top_ids_out,
                        Tensor* top_out) {
    if (logits.data) {
        common::operand::device(logits.device, execution.device(), "candidate_logprobs", "logits");
    }
    if (sampled_ids.data) {
        common::operand::device(sampled_ids.device, execution.device(), "candidate_logprobs",
                                "sampled_ids");
    }
    if (candidate_ids != nullptr) {
        common::operand::device(candidate_ids->device, execution.device(), "candidate_logprobs",
                                "(*candidate_ids)");
    }
    if (allowed != nullptr) {
        common::operand::device(allowed->device, execution.device(), "candidate_logprobs",
                                "(*allowed)");
    }
    if (sampled_out.data) {
        common::operand::device(sampled_out.device, execution.device(), "candidate_logprobs",
                                "sampled_out");
    }
    if (candidates_out != nullptr) {
        common::operand::device(candidates_out->device, execution.device(), "candidate_logprobs",
                                "(*candidates_out)");
    }
    if (top_ids_out != nullptr) {
        common::operand::device(top_ids_out->device, execution.device(), "candidate_logprobs",
                                "(*top_ids_out)");
    }
    if (top_out != nullptr) {
        common::operand::device(top_out->device, execution.device(), "candidate_logprobs",
                                "(*top_out)");
    }

    if (logits.dtype != DType::BF16) { fail("logits must be BF16"); }
    if (logits.ne[0] <= 0 || logits.ne[1] <= 0 || logits.ne[2] != 1 || logits.ne[3] != 1) {
        fail("logits must be rank-2 with positive dimensions");
    }
    const std::int32_t columns = logits.ne[1];
    if (valid_rows <= 0 || valid_rows > logits.ne[0]) {
        fail("valid_rows must be in [1, physical_rows]");
    }
    if (sampled_ids.dtype != DType::I32) { fail("sampled_ids must be I32"); }
    require_shape(sampled_ids, columns, 1, 1, "sampled_ids");
    if (sampled_out.dtype != DType::FP32) { fail("sampled_out must be FP32"); }
    require_shape(sampled_out, columns, 2, 1, "sampled_out");
    if ((candidate_ids == nullptr) != (candidates_out == nullptr)) {
        fail("candidate_ids and candidates_out are given together");
    }
    if (candidate_ids != nullptr) {
        if (candidate_ids->dtype != DType::I32) { fail("candidate_ids must be I32"); }
        if (candidate_ids->ne[0] <= 0) { fail("candidate_ids must be nonempty"); }
        require_shape(*candidate_ids, candidate_ids->ne[0], 1, 1, "candidate_ids");
        if (candidates_out->dtype != DType::FP32) { fail("candidates_out must be FP32"); }
        require_shape(*candidates_out, columns, candidate_ids->ne[0], 2, "candidates_out");
    }
    if ((top_ids_out == nullptr) != (top_out == nullptr)) {
        fail("top_ids_out and top_out are given together");
    }
    if (top_ids_out != nullptr) {
        if (top_ids_out->dtype != DType::I32) { fail("top_ids_out must be I32"); }
        const std::int32_t top_k = top_ids_out->ne[1];
        if (top_k <= 0 || top_k > kMaxTopK) { fail("top_ids_out K must be in [1, 20]"); }
        require_shape(*top_ids_out, columns, top_k, 1, "top_ids_out");
        if (top_out->dtype != DType::FP32) { fail("top_out must be FP32"); }
        require_shape(*top_out, columns, top_k, 2, "top_out");
    }
    if (allowed != nullptr) {
        if (allowed->dtype != DType::I32) { fail("allowed must be I32"); }
        if (allowed->ne[0] <= 0 || static_cast<std::int64_t>(allowed->ne[0]) * 32 < valid_rows) {
            fail("allowed must cover every valid row");
        }
        if (allowed->ne[1] != 1 && allowed->ne[1] != columns) {
            fail("allowed must have one mask or one mask per column");
        }
        require_shape(*allowed, allowed->ne[0], allowed->ne[1], 1, "allowed");
    }

    (void)logits.bytes();
    require_accessible(logits, alignof(std::uint16_t), "logits");
    require_accessible(sampled_ids, alignof(std::int32_t), "sampled_ids");
    require_accessible(sampled_out, alignof(float), "sampled_out");
    if (candidate_ids != nullptr) {
        require_accessible(*candidate_ids, alignof(std::int32_t), "candidate_ids");
        require_accessible(*candidates_out, alignof(float), "candidates_out");
    }
    if (top_ids_out != nullptr) {
        require_accessible(*top_ids_out, alignof(std::int32_t), "top_ids_out");
        require_accessible(*top_out, alignof(float), "top_out");
    }
    if (allowed != nullptr) { require_accessible(*allowed, alignof(std::int32_t), "allowed"); }

    const Tensor* inputs[]  = {&logits, &sampled_ids, candidate_ids, allowed};
    const Tensor* outputs[] = {&sampled_out, candidates_out, top_ids_out, top_out};
    for (std::size_t i = 0; i < std::size(outputs); ++i) {
        const Tensor* output = outputs[i];
        if (output == nullptr) { continue; }
        for (const Tensor* input : inputs) {
            if (input != nullptr && overlaps(*output, *input)) {
                fail("outputs must not overlap inputs");
            }
        }
        for (std::size_t j = i + 1; j < std::size(outputs); ++j) {
            if (outputs[j] != nullptr && overlaps(*output, *outputs[j])) {
                fail("outputs must not overlap each other");
            }
        }
    }

    const std::int32_t candidates     = candidate_ids ? candidate_ids->ne[0] : 0;
    const std::int32_t allowed_stride = allowed && allowed->ne[1] > 1 ? allowed->ne[0] : 0;
    const std::int32_t top_k          = top_ids_out ? top_ids_out->ne[1] : 0;

    sycl::queue& q = sycl_detail::queue_from(execution);
    const auto dispatch = [&]<bool HasMask, bool HasTopK>() {
        const auto run = [&]<int BlockSize>() {
            launch_candidate_logprobs<HasMask, HasTopK, BlockSize>(
                q, static_cast<const std::uint16_t*>(logits.data), valid_rows, logits.ne[0],
                static_cast<const std::int32_t*>(sampled_ids.data),
                candidate_ids ? static_cast<const std::int32_t*>(candidate_ids->data) : nullptr,
                candidates, allowed ? static_cast<const std::int32_t*>(allowed->data) : nullptr,
                allowed_stride, static_cast<float*>(sampled_out.data),
                candidates_out ? static_cast<float*>(candidates_out->data) : nullptr,
                top_ids_out ? static_cast<std::int32_t*>(top_ids_out->data) : nullptr,
                top_out ? static_cast<float*>(top_out->data) : nullptr, top_k, columns);
        };
        if constexpr (HasTopK) {
            if (columns <= 16)
                run.template operator()<512>();
            else
                run.template operator()<256>();
        } else {
            if (columns <= 32)
                run.template operator()<1024>();
            else
                run.template operator()<256>();
        }
    };
    const bool has_mask = (allowed != nullptr);
    const bool has_topk = (top_k > 0);
    if (has_mask && has_topk)
        dispatch.template operator()<true, true>();
    else if (has_mask && !has_topk)
        dispatch.template operator()<true, false>();
    else if (!has_mask && has_topk)
        dispatch.template operator()<false, true>();
    else
        dispatch.template operator()<false, false>();
}

} // namespace ninfer::ops
