#pragma once

#include "models/common/context/request_ledger.h"
#include "ninfer/types.h"

#include <array>
#include <cstdint>
#include <span>
#include <vector>

namespace ninfer::models::speculative {

inline constexpr std::uint32_t kLookupDraftCapacity   = 15;
inline constexpr std::uint32_t kLookupMinMatchMaximum = 16;
// Backward agreement is measured up to this many tokens for one earlier occurrence.
inline constexpr std::uint32_t kLookupMatchCap = 32;
// Earlier occurrences examined per proposal, most recent first.
inline constexpr std::uint32_t kLookupCandidateCap = 32;

// Draft tokens proposed for one row from its own token history. count == 0 means none.
struct LookupDrafts {
    std::array<TokenId, kLookupDraftCapacity> tokens{};
    std::uint32_t count = 0;

    [[nodiscard]] std::span<const TokenId> view() const noexcept {
        return std::span(tokens).first(count);
    }
};

// One row's lookup candidate for a round in flight. match == 0 means no candidate; `used`
// tells whether the row's window was filled from it.
struct LookupChoice {
    LookupDrafts drafts;
    std::uint32_t match = 0;
    bool used           = false;
};

// Index over one append-only token sequence. It proposes the tokens that followed the earlier
// place whose preceding tokens agree with the longest suffix of the sequence. The index owns a
// copy of the tokens; a proposal is a guess and carries no correctness obligation.
class SuffixLookup {
public:
    // min_match in [1, kLookupMinMatchMaximum]: the shortest suffix agreement that proposes.
    explicit SuffixLookup(std::uint32_t min_match, std::uint32_t reserve_tokens = 0);
    [[nodiscard]] static std::size_t capacity_bytes(std::uint32_t max_tokens);

    [[nodiscard]] std::uint32_t min_match() const noexcept { return min_match_; }

    [[nodiscard]] std::size_t size() const noexcept { return tokens_.size(); }

    void append(std::span<const TokenId> tokens);
    // Appends what `committed` gained since the last call. The caller guarantees the indexed
    // prefix is unchanged; a shorter sequence rebuilds the index from it.
    void sync(const context::TokenView& committed);
    void clear() noexcept;

    // Fills all of `continuation` and returns the agreement length in
    // [min_match, kLookupMatchCap], or returns 0 and leaves `continuation` unspecified when no
    // earlier occurrence agrees on min_match tokens. Among the examined occurrences the longest
    // agreement wins, then the most recent. A continuation that reaches the end of the sequence
    // continues from its own output.
    [[nodiscard]] std::uint32_t propose(std::span<TokenId> continuation) const noexcept;

private:
    [[nodiscard]] std::uint32_t bucket(std::size_t end) const noexcept;
    void insert(std::size_t end) noexcept;
    void rebuild_table(std::size_t buckets);
    void index_appended(std::size_t first);

    std::uint32_t min_match_;
    std::vector<TokenId> tokens_;
    // head_[bucket] and previous_[end] hold 1 + the end index of an n-gram, or 0 for none.
    std::vector<std::uint32_t> head_, previous_;
};

struct LookupEvidence {
    std::uint32_t agreed = 0;
    bool rejected        = false;
};

// Compares a proposal with the tokens a verified round emitted. Evidence ends at the first
// difference or where either sequence ends, whichever comes first.
[[nodiscard]] LookupEvidence score_lookup(std::span<const TokenId> proposal,
                                          std::span<const TokenId> emitted) noexcept;

// Per-request choice between lookup drafts and the model drafter for one row. Both estimates
// are recency-weighted and start from priors that fade with observations.
class LookupArbiter {
public:
    explicit LookupArbiter(std::uint32_t min_match);

    // Expected number of leading drafts the target keeps among `depth` offered.
    [[nodiscard]] double expected_lookup(std::uint32_t match, std::uint32_t depth) const noexcept;
    [[nodiscard]] double expected_model(std::uint32_t depth) const noexcept;

    // Both sources fill the same verification window of the same round, so the round costs
    // the same either way and expected committed tokens per millisecond orders as expected
    // accepted drafts.
    [[nodiscard]] bool prefer_lookup(std::uint32_t match, std::uint32_t depth) const noexcept;

    // Evidence about a lookup proposal with the given agreement length, from any verified round.
    void observe_lookup(std::uint32_t match, LookupEvidence evidence) noexcept;
    // A verified round whose window the model drafter filled.
    void observe_model(std::uint32_t depth, std::uint32_t accepted) noexcept;

private:
    struct Survival {
        float kept = 0.0f, tested = 0.0f;
        float realized_kept = 0.0f, rounds = 0.0f;
        std::uint32_t observations = 0, rejections = 0;
    };

    [[nodiscard]] std::size_t match_class(std::uint32_t match) const noexcept;

    std::uint32_t min_match_;
    std::array<Survival, 3> lookup_;
    float model_accepted_, model_rounds_;
};

// Derived per-request state: the index over the request's ledger and the source statistics.
struct LookupDraftState {
    explicit LookupDraftState(std::uint32_t min_match, std::uint32_t reserve_tokens = 0)
        : index(min_match, reserve_tokens), arbiter(min_match) {}

    SuffixLookup index;
    LookupArbiter arbiter;
};

} // namespace ninfer::models::speculative
