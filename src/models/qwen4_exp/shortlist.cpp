#include "models/qwen4_exp/shortlist.h"

namespace ninfer::models::qwen4_exp::shortlist {
namespace {
bool is_fixed(TokenId id) {
    return id < base_rows || (id >= control_first && id <= control_last);
}
} // namespace

void fill_fixed(std::span<TokenId, fixed> output, std::uint32_t public_tokens) {
    auto dest = output.begin();
    for (TokenId id = 0; id < base_rows; ++id)
        *dest++ = static_cast<std::uint32_t>(id) < public_tokens ? id : -1;
    for (TokenId id = control_first; id <= control_last; ++id)
        *dest++ = static_cast<std::uint32_t>(id) < public_tokens ? id : -1;
}

void History::update(const context::RequestLedger& ledger, std::uint32_t public_tokens) {
    if (seen_.empty()) seen_.resize((public_tokens + 31U) / 32U);
    while (frontier_ < ledger.size()) {
        const auto id = ledger[frontier_++];
        if (id < 0 || static_cast<std::uint32_t>(id) >= public_tokens || is_fixed(id)) continue;
        auto& word     = seen_[id / 32];
        const auto bit = 1U << (id % 32);
        if (word & bit) continue;
        if (ids.size() == capacity) {
            const auto evicted = ids[next_];
            seen_[evicted / 32] &= ~(1U << (evicted % 32));
            ids[next_] = id;
            next_      = (next_ + 1) % capacity;
        } else {
            ids.push_back(id);
        }
        word |= bit;
    }
}
} // namespace ninfer::models::qwen4_exp::shortlist
