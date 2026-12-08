#include "models/common/speculative/lookup.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace ninfer::models::speculative {
namespace {

constexpr std::size_t kMinimumBuckets = 1024;

// Prior per match class: survival of one lookup draft given the earlier ones were kept,
// weighted as kPriorTokens observed tokens.
constexpr std::array<float, 3> kPriorSurvival{0.5f, 0.75f, 0.9f};
constexpr float kPriorTokens      = 4.0f;
constexpr float kMaximumSurvival  = 0.995f;
constexpr float kLookupDecay      = 0.9f;
constexpr float kModelDecay       = 0.9f;
constexpr float kPriorModelAccept = 2.0f;

std::size_t bucket_capacity(std::size_t tokens) {
    return std::max(kMinimumBuckets, std::bit_ceil(2 * tokens));
}

} // namespace

std::size_t SuffixLookup::capacity_bytes(std::uint32_t max_tokens) {
    return std::size_t(max_tokens) * (sizeof(TokenId) + sizeof(std::uint32_t)) +
           bucket_capacity(max_tokens) * sizeof(std::uint32_t);
}

SuffixLookup::SuffixLookup(std::uint32_t min_match, std::uint32_t reserve_tokens)
    : min_match_(min_match) {
    if (!min_match || min_match > kLookupMinMatchMaximum)
        throw std::invalid_argument("lookup minimum match is outside its supported range");
    if (reserve_tokens) {
        tokens_.reserve(reserve_tokens);
        previous_.reserve(reserve_tokens);
        head_.reserve(bucket_capacity(reserve_tokens));
    }
}

std::uint32_t SuffixLookup::bucket(std::size_t end) const noexcept {
    std::uint64_t hash = 0x9e3779b97f4a7c15ULL;
    for (std::size_t i = end + 1 - min_match_; i <= end; ++i) {
        hash ^= static_cast<std::uint32_t>(tokens_[i]);
        hash *= 0xff51afd7ed558ccdULL;
        hash ^= hash >> 32;
    }
    return static_cast<std::uint32_t>(hash) & static_cast<std::uint32_t>(head_.size() - 1);
}

void SuffixLookup::insert(std::size_t end) noexcept {
    if (end + 1 < min_match_) {
        previous_[end] = 0;
        return;
    }
    auto& head     = head_[bucket(end)];
    previous_[end] = head;
    head           = static_cast<std::uint32_t>(end + 1);
}

void SuffixLookup::rebuild_table(std::size_t buckets) {
    // Ascending insertion keeps every chain ordered from the most recent end.
    head_.assign(buckets, 0);
    for (std::size_t end = 0; end < previous_.size(); ++end) insert(end);
}

void SuffixLookup::append(std::span<const TokenId> tokens) {
    if (tokens.empty()) return;
    const auto first = tokens_.size();
    if (tokens.size() >= std::numeric_limits<std::uint32_t>::max() - first)
        throw std::length_error("lookup sequence exceeds its index range");
    tokens_.insert(tokens_.end(), tokens.begin(), tokens.end());
    index_appended(first);
}

void SuffixLookup::index_appended(std::size_t first) {
    previous_.resize(tokens_.size());
    const auto wanted = bucket_capacity(tokens_.size());
    if (head_.size() < wanted) {
        rebuild_table(std::max(wanted, 2 * head_.size()));
        return;
    }
    for (auto end = first; end < tokens_.size(); ++end) insert(end);
}

void SuffixLookup::sync(const context::TokenView& committed) {
    const auto size = committed.size();
    if (size < tokens_.size()) clear();
    if (size == tokens_.size()) return;
    const auto first = tokens_.size();
    if (size >= std::numeric_limits<std::uint32_t>::max())
        throw std::length_error("lookup sequence exceeds its index range");
    tokens_.resize(size);
    committed.copy(first, std::span(tokens_).subspan(first));
    index_appended(first);
}

void SuffixLookup::clear() noexcept {
    tokens_.clear();
    previous_.clear();
    std::ranges::fill(head_, 0);
}

std::uint32_t SuffixLookup::propose(std::span<TokenId> continuation) const noexcept {
    const auto size = tokens_.size();
    if (continuation.empty() || size <= min_match_) return 0;
    const auto tail      = size - 1;
    std::uint32_t best = 0, examined = 0;
    std::size_t best_end = 0;
    for (auto link = head_[bucket(tail)]; link && examined < kLookupCandidateCap;) {
        const std::size_t end = link - 1;
        link                  = previous_[end];
        if (end == tail) continue;
        ++examined;
        const auto limit =
            static_cast<std::uint32_t>(std::min<std::size_t>(kLookupMatchCap, end + 1));
        std::uint32_t agree = 0;
        while (agree < limit && tokens_[end - agree] == tokens_[tail - agree]) ++agree;
        if (agree < min_match_ || agree <= best) continue;
        best     = agree;
        best_end = end;
        if (agree == kLookupMatchCap) break;
    }
    if (!best) return 0;
    const auto begin = best_end + 1;
    for (std::size_t i = 0; i < continuation.size(); ++i) {
        const auto source = begin + i;
        continuation[i]   = source < size ? tokens_[source] : continuation[source - size];
    }
    return best;
}

LookupEvidence score_lookup(std::span<const TokenId> proposal,
                            std::span<const TokenId> emitted) noexcept {
    const auto compared = std::min(proposal.size(), emitted.size());
    std::size_t agreed  = 0;
    while (agreed < compared && proposal[agreed] == emitted[agreed]) ++agreed;
    return {static_cast<std::uint32_t>(agreed), agreed < compared};
}

LookupArbiter::LookupArbiter(std::uint32_t min_match)
    : min_match_(min_match), model_accepted_(kPriorModelAccept), model_rounds_(1.0f) {
    if (!min_match || min_match > kLookupMinMatchMaximum)
        throw std::invalid_argument("lookup minimum match is outside its supported range");
    for (std::size_t i = 0; i < lookup_.size(); ++i)
        lookup_[i] = {kPriorSurvival[i] * kPriorTokens, kPriorTokens, 0.0f, 0.0f, 0, 0};
}

std::size_t LookupArbiter::match_class(std::uint32_t match) const noexcept {
    return match >= 4 * min_match_ ? 2 : match >= 2 * min_match_ ? 1 : 0;
}

double LookupArbiter::expected_lookup(std::uint32_t match, std::uint32_t depth) const noexcept {
    if (match < min_match_ || !depth) return 0.0;
    const auto& stats   = lookup_[match_class(match)];
    const auto survival = std::min<double>(kMaximumSurvival, stats.kept / stats.tested);
    // Sum of survival^j for j in [1, depth].
    const double geometric = survival * (1.0 - std::pow(survival, depth)) / (1.0 - survival);
    // Cap optimistic geometric survival by the recency-weighted realized mean once a match class
    // has enough mixed observations (at least 4 rounds including a rejection).
    if (stats.observations >= 4 && stats.rejections > 0 && stats.rounds > 0.0f) {
        const double realized =
            std::min<double>(depth, static_cast<double>(stats.realized_kept / stats.rounds));
        return std::min(geometric, realized);
    }
    return geometric;
}

double LookupArbiter::expected_model(std::uint32_t depth) const noexcept {
    return std::min<double>(depth, model_accepted_ / model_rounds_);
}

bool LookupArbiter::prefer_lookup(std::uint32_t match, std::uint32_t depth) const noexcept {
    return expected_lookup(match, depth) > expected_model(depth);
}

void LookupArbiter::observe_lookup(std::uint32_t match, LookupEvidence evidence) noexcept {
    if (match < min_match_ || (!evidence.agreed && !evidence.rejected)) return;
    auto& stats         = lookup_[match_class(match)];
    stats.kept          = stats.kept * kLookupDecay + static_cast<float>(evidence.agreed);
    stats.tested        = stats.tested * kLookupDecay + static_cast<float>(evidence.agreed) +
                          (evidence.rejected ? 1.0f : 0.0f);
    stats.realized_kept = stats.realized_kept * kLookupDecay + static_cast<float>(evidence.agreed);
    stats.rounds        = stats.rounds * kLookupDecay + 1.0f;
    ++stats.observations;
    if (evidence.rejected) ++stats.rejections;
}

void LookupArbiter::observe_model(std::uint32_t depth, std::uint32_t accepted) noexcept {
    if (!depth) return;
    model_accepted_ = model_accepted_ * kModelDecay + static_cast<float>(std::min(depth, accepted));
    model_rounds_   = model_rounds_ * kModelDecay + 1.0f;
}

} // namespace ninfer::models::speculative
