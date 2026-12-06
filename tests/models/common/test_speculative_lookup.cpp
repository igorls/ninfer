#include "models/common/speculative/lookup.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace ninfer;
using namespace ninfer::models;
using namespace ninfer::models::speculative;
using Tokens = std::vector<TokenId>;

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

template <class F>
void rejects(F run, const char* message) {
    try {
        run();
    } catch (const std::invalid_argument&) { return; }
    throw std::runtime_error(message);
}

SuffixLookup index_of(const Tokens& tokens, std::uint32_t min_match) {
    SuffixLookup lookup(min_match);
    lookup.append(tokens);
    return lookup;
}

struct Proposal {
    std::uint32_t match = 0;
    Tokens tokens;
    bool operator==(const Proposal&) const = default;
};

Proposal propose(const SuffixLookup& lookup, std::size_t count) {
    Proposal out{0, Tokens(count)};
    out.match = lookup.propose(out.tokens);
    if (!out.match) out.tokens.clear();
    return out;
}

// Independent statement of the contract without the candidate cap: every earlier end, longest
// backward agreement, then the most recent, continued from its own output past the end.
Proposal reference(const Tokens& tokens, std::uint32_t min_match, std::size_t count) {
    Proposal out;
    if (tokens.size() <= min_match) return out;
    const auto tail      = tokens.size() - 1;
    std::size_t best_end = 0;
    for (std::size_t end = 0; end < tail; ++end) {
        std::uint32_t agree = 0;
        while (agree < kLookupMatchCap && agree <= end &&
               tokens[end - agree] == tokens[tail - agree])
            ++agree;
        if (agree >= min_match && agree >= out.match) {
            out.match = agree;
            best_end  = end;
        }
    }
    if (!out.match) return out;
    for (std::size_t i = 0; i < count; ++i) {
        const auto source = best_end + 1 + i;
        out.tokens.push_back(source < tokens.size() ? tokens[source]
                                                    : out.tokens[source - tokens.size()]);
    }
    return out;
}

void lookup_matches() {
    rejects([] { SuffixLookup{0}; }, "accepted a zero minimum match");
    rejects([] { SuffixLookup{kLookupMinMatchMaximum + 1}; }, "accepted an oversized match");

    // Two agreeing tokens propose only when the minimum allows it.
    const Tokens short_repeat{1, 2, 3, 9, 8, 1, 2};
    require(!propose(index_of(short_repeat, 3), 4).match, "proposed below the minimum match");
    require((propose(index_of(short_repeat, 2), 4) == Proposal{2, {3, 9, 8, 1}}),
            "minimum-length agreement did not propose its continuation");
    require(!propose(index_of({4, 5, 6}, 2), 4).match, "proposed without an earlier occurrence");
    require(!propose(index_of({4, 5}, 2), 4).match, "proposed from the tail itself");
    Tokens none;
    require(!index_of(short_repeat, 2).propose(none), "proposed into an empty window");

    // The longest agreement wins over a more recent, shorter one.
    const Tokens longest{1, 2, 3, 4, 5, 9, 3, 4, 6, 1, 2, 3, 4};
    require((propose(index_of(longest, 2), 3) == Proposal{4, {5, 9, 3}}),
            "the longest agreement did not win");
    // Among equal agreements the most recent wins.
    const Tokens recent{7, 1, 2, 5, 8, 1, 2, 6, 9, 1, 2};
    require((propose(index_of(recent, 2), 2) == Proposal{2, {6, 9}}),
            "the most recent agreement did not win");
    // A continuation that reaches the end repeats from its own output.
    const Tokens periodic{5, 6, 5, 6, 5, 6};
    require((propose(index_of(periodic, 2), 7) == Proposal{4, {5, 6, 5, 6, 5, 6, 5}}),
            "a periodic continuation did not repeat");
    const Tokens run(40, 3);
    require((propose(index_of(run, 4), 5) == Proposal{kLookupMatchCap, {3, 3, 3, 3, 3}}),
            "agreement was not capped");
}

void lookup_candidate_cap() {
    // The oldest occurrence agrees on four tokens but lies beyond the examined candidates.
    Tokens tokens{50, 51, 1, 2, 77};
    const auto fillers = kLookupCandidateCap + 8;
    for (TokenId i = 0; i < static_cast<TokenId>(fillers); ++i) {
        tokens.insert(tokens.end(), {1000 + i, 1, 2, 2000 + i});
    }
    tokens.insert(tokens.end(), {50, 51, 1, 2});
    const auto capped = propose(index_of(tokens, 2), 1);
    require((capped == Proposal{2, {2000 + static_cast<TokenId>(fillers) - 1}}),
            "the candidate cap did not keep the most recent agreement");
    require(reference(tokens, 2, 1).match == 4, "cap fixture lost its distant agreement");
}

void lookup_incremental() {
    std::mt19937 rng(20261201);
    for (const std::uint32_t min_match : {1U, 2U, 3U, 5U}) {
        // A small alphabet repeats often; short sequences keep the candidate cap inactive.
        for (const auto [alphabet, length] : {std::pair{3, 30}, std::pair{6, 30}}) {
            Tokens tokens(length);
            for (auto& token : tokens) token = static_cast<TokenId>(rng() % alphabet);
            SuffixLookup grown(min_match);
            std::size_t indexed = 0;
            while (indexed < tokens.size()) {
                const auto step = std::min<std::size_t>(1 + rng() % 4, tokens.size() - indexed);
                // Split the committed prefix across input and generated spans at any place.
                const auto split = rng() % (indexed + step + 1);
                const std::span committed(tokens.data(), indexed + step);
                grown.sync(context::TokenView(committed.first(split), committed.subspan(split)));
                indexed += step;
                const Tokens prefix(tokens.begin(), tokens.begin() + indexed);
                const auto expected = reference(prefix, min_match, 9);
                require(grown.size() == indexed && propose(grown, 9) == expected,
                        "incremental index differs from the contract");
                require(propose(index_of(prefix, min_match), 9) == expected,
                        "rebuilt index differs from the contract");
            }
        }
    }
    // Large alphabet, planted repeats, several table growths.
    Tokens tokens;
    for (int i = 0; i < 6000; ++i) tokens.push_back(static_cast<TokenId>(100000 + rng() % 50000));
    const Tokens phrase(tokens.begin() + 700, tokens.begin() + 760);
    SuffixLookup grown(3);
    grown.append(tokens);
    for (std::size_t i = 0; i < 20; ++i) {
        const TokenId token = phrase[i];
        tokens.push_back(token);
        grown.append(std::span(&token, 1));
        require(propose(grown, 15) == reference(tokens, 3, 15),
                "grown table differs from the contract");
    }
    const auto final_proposal = propose(grown, 15);
    require(final_proposal.match == 20 &&
                std::equal(final_proposal.tokens.begin(), final_proposal.tokens.end(),
                           phrase.begin() + 20),
            "planted repeat was not continued");

    // A shorter sequence rebuilds the index; clearing empties it.
    const Tokens other{9, 8, 7, 9, 8};
    grown.sync(context::TokenView(other));
    require(grown.size() == other.size() && propose(grown, 2) == reference(other, 3, 2) &&
                (propose(index_of(other, 2), 2) == Proposal{2, {7, 9}}),
            "a shorter sequence did not rebuild the index");
    grown.clear();
    require(!grown.size() && !propose(grown, 2).match, "cleared index still proposes");
}

void evidence() {
    const Tokens proposal{1, 2, 3, 4};
    const auto same = [&](std::initializer_list<TokenId> emitted, std::uint32_t agreed,
                          bool rejected) {
        const Tokens tokens(emitted);
        const auto e = score_lookup(proposal, tokens);
        return e.agreed == agreed && e.rejected == rejected;
    };
    require(same({1, 2, 9}, 2, true), "a difference was not scored as a rejection");
    require(same({1, 2}, 2, false), "an undecided token was scored as a rejection");
    require(same({1, 2, 3, 4, 5}, 4, false), "a kept window was scored as a rejection");
    require(same({7}, 0, true), "a first-token difference was not a rejection");
    require(same({}, 0, false), "an empty round produced evidence");
}

void arbitration() {
    constexpr std::uint32_t n = 3;
    rejects([] { LookupArbiter{0}; }, "arbiter accepted a zero minimum match");
    const LookupArbiter fresh(n);
    // Priors: only a long agreement is trusted before any evidence.
    require(!fresh.prefer_lookup(n, 7) && !fresh.prefer_lookup(2 * n - 1, 15),
            "a short agreement was trusted without evidence");
    require(fresh.prefer_lookup(4 * n, 7) && fresh.prefer_lookup(4 * n, 15),
            "a long agreement was not trusted without evidence");
    require(fresh.expected_lookup(n - 1, 7) == 0.0 && fresh.expected_lookup(4 * n, 0) == 0.0 &&
                !fresh.prefer_lookup(n - 1, 7),
            "an agreement below the minimum has a yield");
    require(fresh.expected_lookup(4 * n, 15) > fresh.expected_lookup(4 * n, 7) &&
                fresh.expected_lookup(4 * n, 7) > fresh.expected_lookup(2 * n, 7) &&
                fresh.expected_lookup(2 * n, 7) > fresh.expected_lookup(n, 7),
            "lookup yield is not ordered by depth and agreement class");
    require(fresh.expected_model(1) == 1.0 && fresh.expected_model(15) == fresh.expected_model(7),
            "model yield is not bounded by depth");

    // Rejections withdraw trust from the observed class only.
    LookupArbiter rejected(n);
    for (int i = 0; i < 6; ++i) rejected.observe_lookup(4 * n, {0, true});
    require(!rejected.prefer_lookup(4 * n, 15), "rejections did not withdraw trust");
    require(rejected.expected_lookup(n, 7) == fresh.expected_lookup(n, 7) &&
                rejected.expected_lookup(2 * n, 7) == fresh.expected_lookup(2 * n, 7),
            "evidence leaked between agreement classes");

    // Kept windows build trust, including censored ones; empty evidence is ignored.
    LookupArbiter kept(n);
    kept.observe_lookup(n, {0, false});
    require(kept.expected_lookup(n, 7) == fresh.expected_lookup(n, 7), "empty evidence counted");
    kept.observe_lookup(n, {1, false});
    require(kept.expected_lookup(n, 7) > fresh.expected_lookup(n, 7),
            "censored agreement lowered the estimate");
    for (int i = 0; i < 12; ++i) kept.observe_lookup(n, {7, false});
    require(kept.prefer_lookup(n, 7) && kept.expected_lookup(n, 7) > 6.0,
            "kept windows did not build trust");

    // The choice follows the model drafter's observed yield at the same depth.
    for (int i = 0; i < 40; ++i) kept.observe_model(7, 7);
    require(kept.expected_model(7) > 6.9 && !kept.prefer_lookup(n, 7),
            "a fully accepted drafter did not keep its window");
    require(kept.expected_model(3) == 3.0, "model yield exceeds a shallower depth");
    for (int i = 0; i < 40; ++i) kept.observe_model(7, 2);
    require(std::abs(kept.expected_model(7) - 2.0) < 0.1 && kept.prefer_lookup(n, 7),
            "the drafter estimate did not follow recent rounds");
    kept.observe_model(0, 0);
    require(std::abs(kept.expected_model(7) - 2.0) < 0.1, "an empty model round counted");

    // One rejection per window at a mid position: yield tracks what such a source keeps.
    LookupArbiter mixed(n);
    for (int i = 0; i < 60; ++i) mixed.observe_lookup(2 * n, {i % 2 ? 7U : 3U, i % 2 == 0});
    const auto yield = mixed.expected_lookup(2 * n, 7);
    require(yield > 3.5 && yield < 6.0, "mixed evidence produced an implausible yield");

    // Bimodal bursty hits + early misses: realized-mean cap prevents geometric survival
    // from over-predicting lookup yield against a strong drafter.
    LookupArbiter bursty(n);
    for (int i = 0; i < 20; ++i) {
        bursty.observe_lookup(4 * n, {15, false});
        bursty.observe_lookup(4 * n, {0, true});
        bursty.observe_lookup(4 * n, {0, true});
        bursty.observe_lookup(4 * n, {0, true});
        bursty.observe_model(7, 4);
    }
    require(bursty.expected_lookup(4 * n, 15) <= 4.0 && !bursty.prefer_lookup(4 * n, 15),
            "realized-mean cap did not rein in bimodal lookup overestimate");
}

} // namespace

int main() {
    try {
        lookup_matches();
        lookup_candidate_cap();
        lookup_incremental();
        evidence();
        arbitration();
        std::cout << "PASS speculative lookup index and source arbitration\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
