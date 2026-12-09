#pragma once

#include "runtime/contract/execution.h"

#include <bit>
#include <cstddef>
#include <cstdint>
#include <string>
#include <variant>
#include <vector>

namespace ninfer::runtime {

struct WorkPayloadCapacity {
    std::size_t compute_work, context_work, decision, commit;
    std::size_t rank_context_storage, coordinator_context_storage;
    std::size_t compute_result;
};

struct SessionEpoch {
    std::uint64_t value                                         = 0;
    friend bool operator==(SessionEpoch, SessionEpoch) noexcept = default;
};

struct SequenceId {
    std::uint64_t value                                     = 0;
    std::uint64_t generation                                = 0;
    friend bool operator==(SequenceId, SequenceId) noexcept = default;
};

struct ResidencyId {
    LaneId lane;
    std::uint64_t generation                                  = 0;
    friend bool operator==(ResidencyId, ResidencyId) noexcept = default;
};

enum class FrameKind : std::uint8_t { Compute, Context };

struct FrameId {
    FrameKind kind                                    = FrameKind::Compute;
    std::uint32_t index                               = 0;
    std::uint64_t generation                          = 0;
    friend bool operator==(FrameId, FrameId) noexcept = default;
};

struct ExecutionTicket {
    SessionEpoch epoch;
    std::uint64_t id = 0;
    FrameId frame;
    friend bool operator==(ExecutionTicket, ExecutionTicket) noexcept = default;
};

struct CommandSequence {
    std::uint64_t value                                               = 0;
    friend bool operator==(CommandSequence, CommandSequence) noexcept = default;
};

struct ExecutionCapacity {
    std::uint32_t compute_frames = 1;
    std::uint32_t context_frames = 1;
};

struct ExecutionMember {
    SequenceId sequence;
    ResidencyId residency;
};

struct CommitReceipt {
    ExecutionTicket ticket;
    CommandSequence command;
};

// Each row retains the proposal prefix used to build its masks. Positions include the final
// target-only decision, so an empty proposal still requests one position.
struct DecisionRequest {
    struct Row {
        std::uint32_t member = 0;
        std::vector<TokenId> drafts;
    };

    std::uint32_t stage      = 0;
    std::uint32_t vocabulary = 0;
    std::vector<Row> rows;
};

// Reserved device-resident mask key indicating an all-ones (unconstrained) GPU fill.
// Session-generated exact mask keys start at 2; 0 denotes unknown/per-position.
inline constexpr std::uint64_t kAllOnesGrammarMaskKey = 1;

struct DecisionInput {
    struct Row {
        std::uint32_t member                = 0;
        std::uint32_t positions             = 0;
        std::uint32_t dead_positions        = 0;
        std::uint32_t constrained_positions = 0;
        std::uint64_t broadcast_key         = 0;
        std::vector<std::uint32_t> words;
    };

    std::uint32_t stage = 0;
    std::vector<Row> rows;
};

[[nodiscard]] inline bool valid_decision_row(const DecisionInput::Row& row,
                                             std::uint32_t expected_positions,
                                             std::size_t words_per_position) noexcept {
    if (expected_positions == 0 || expected_positions > 32 ||
        row.positions != expected_positions) {
        return false;
    }
    if ((std::uint64_t(row.dead_positions) >> expected_positions) != 0 ||
        (std::uint64_t(row.constrained_positions) >> expected_positions) != 0) {
        return false;
    }
    if ((row.dead_positions & row.constrained_positions) != 0) { return false; }
    if (row.constrained_positions == 0) {
        return row.broadcast_key == 0 && row.words.empty();
    }
    if (row.broadcast_key != 0) {
        return row.broadcast_key != kAllOnesGrammarMaskKey &&
               row.words.size() == words_per_position;
    }
    return row.words.size() ==
           static_cast<std::size_t>(std::popcount(row.constrained_positions)) * words_per_position;
}

template <class Types>
struct ExecutionRequest {
    ExecutionTicket ticket;
    CommandSequence command;
    typename Types::Work work;
};

struct DecisionNeeded {
    ExecutionTicket ticket;
    DecisionRequest request;
};

struct DecisionConsumed {
    struct Row {
        std::uint32_t member = 0;
        std::size_t bytes    = 0;
    };

    ExecutionTicket ticket;
    std::uint32_t stage = 0;
    std::vector<Row> rows;
};

template <class Types>
struct ResultReady {
    ExecutionTicket ticket;
    typename Types::Result result;
    ExecutionSample execution;
};

struct DeviceRetired {
    ExecutionTicket ticket;
    CommandSequence command;
    RankExecutionObservation observed;
    // Filled by the Executor after its existing retirement condition is satisfied. This
    // coordinator-local sample is not sent over the wire.
    ExecutionSample execution;
};

struct ExecutionFailed {
    ExecutionTicket ticket;
    std::string message;
};

template <class Types>
using ExecutionEvent = std::variant<DecisionNeeded, DecisionConsumed, ResultReady<Types>,
                                    DeviceRetired, ExecutionFailed>;

} // namespace ninfer::runtime
