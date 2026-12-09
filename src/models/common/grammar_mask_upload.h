#pragma once

#include "ninfer/ops/sampling.h"
#include "runtime/executor/contract.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

namespace ninfer::models {

enum class GrammarMaskMode : std::uint8_t {
    Unconstrained,
    Broadcast,
    PerPosition,
};

struct GrammarMaskUploadResult {
    GrammarMaskMode mode = GrammarMaskMode::Unconstrained;
    ops::SamplingMask mask{};
    std::size_t uploaded_bytes = 0;
};

// Tracks device-resident grammar mask keys per (batch_slot, position) so unconstrained positions
// and repeated identical broadcast masks (such as long reasoning prose or free-text spans) skip
// H2D uploads while preserving bit-exact sampling and logprobs semantics.
class GrammarMaskUploadCache {
public:
    GrammarMaskUploadCache() = default;

    void reset(std::size_t max_slots, std::size_t max_width) {
        max_slots_ = max_slots;
        max_width_ = max_width;
        resident_.assign(max_slots * max_width, 0);
    }

    void invalidate_all() noexcept {
        std::fill(resident_.begin(), resident_.end(), std::uint64_t{0});
    }

    // Applies one validated DecisionInput::Row to device slot `slot` with base pointer
    // `device_base` and `words_per_position` u32 words per position.
    // - upload_run(start_pos, count, words_span): copies `count` contiguous position masks to
    //   device slot `(slot, start_pos .. start_pos + count - 1)`.
    // - fill_all_ones(start_pos, count): device-fills `count` contiguous positions at
    //   `(slot, start_pos .. start_pos + count - 1)` with 0xFF bytes (0 H2D bytes).
    template <class UploadRun, class FillAllOnes>
    [[nodiscard]] GrammarMaskUploadResult
    apply(std::size_t slot, const runtime::DecisionInput::Row& row,
          const std::uint32_t* device_base, std::size_t words_per_position,
          UploadRun&& upload_run, FillAllOnes&& fill_all_ones) {
        if (slot >= max_slots_ || row.positions > max_width_) {
            throw std::logic_error("grammar mask slot or width exceeds cache capacity");
        }
        if (row.constrained_positions == 0) {
            return {GrammarMaskMode::Unconstrained, {nullptr, 0}, 0};
        }
        const std::size_t row_base = slot * max_width_;
        if (row.broadcast_key != 0) {
            std::size_t uploaded = 0;
            if (resident_[row_base] != row.broadcast_key) {
                upload_run(std::size_t{0}, std::size_t{1},
                           std::span<const std::uint32_t>(row.words.data(), words_per_position));
                resident_[row_base] = row.broadcast_key;
                uploaded            = words_per_position * sizeof(std::uint32_t);
            }
            return {GrammarMaskMode::Broadcast, {device_base, 0}, uploaded};
        }
        std::size_t uploaded   = 0;
        std::size_t src_offset = 0;
        std::size_t p          = 0;
        while (p < row.positions) {
            if ((row.constrained_positions & (std::uint32_t{1} << p)) != 0) {
                const std::size_t start = p;
                while (p < row.positions &&
                       (row.constrained_positions & (std::uint32_t{1} << p)) != 0) {
                    resident_[row_base + p] = 0;
                    ++p;
                }
                const std::size_t count = p - start;
                const std::size_t words = count * words_per_position;
                upload_run(start, count,
                           std::span<const std::uint32_t>(row.words.data() + src_offset, words));
                src_offset += words;
                uploaded += words * sizeof(std::uint32_t);
            } else if (resident_[row_base + p] != runtime::kAllOnesGrammarMaskKey) {
                const std::size_t start = p;
                while (p < row.positions &&
                       (row.constrained_positions & (std::uint32_t{1} << p)) == 0 &&
                       resident_[row_base + p] != runtime::kAllOnesGrammarMaskKey) {
                    resident_[row_base + p] = runtime::kAllOnesGrammarMaskKey;
                    ++p;
                }
                fill_all_ones(start, p - start);
            } else {
                ++p;
            }
        }
        return {GrammarMaskMode::PerPosition,
                {device_base, static_cast<std::int32_t>(words_per_position)},
                uploaded};
    }

private:
    std::size_t max_slots_ = 0;
    std::size_t max_width_ = 0;
    std::vector<std::uint64_t> resident_;
};

} // namespace ninfer::models
