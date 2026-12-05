#include "models/qwen4_exp/shortlist.h"

#include <algorithm>
#include <array>
#include <iostream>
#include <stdexcept>

namespace {
using namespace ninfer;
namespace shortlist = models::qwen4_exp::shortlist;

void require(bool value, const char* message) {
    if (!value) throw std::runtime_error(message);
}

void qualify() {
    constexpr std::uint32_t public_tokens = shortlist::control_last + 1;
    std::array<TokenId, shortlist::fixed> base{};
    shortlist::fill_fixed(base, public_tokens);
    require(std::ranges::is_sorted(base) && std::ranges::adjacent_find(base) == base.end(),
            "fixed candidates must be sorted and distinct");
    require(base.front() == 0 && base[shortlist::base_rows - 1] == shortlist::base_rows - 1 &&
                base[shortlist::base_rows] == shortlist::control_first &&
                base.back() == shortlist::control_last,
            "framing tokens must remain available");
    std::vector<TokenId> rare;
    for (TokenId id = 0; rare.size() < shortlist::capacity + 1; ++id)
        if (!std::ranges::binary_search(base, id)) rare.push_back(id);

    const std::array prompt{base.front(), rare[0],     rare[0],
                            base.back(),  TokenId{-1}, TokenId{public_tokens}};
    models::context::RequestLedger ledger(prompt);
    ledger.reserve_output(rare.size() + 1);
    shortlist::History history;
    history.update(ledger, public_tokens);
    require(history.ids == std::vector{rare.front()}, "duplicate, fixed or private ID in the tail");
    ledger.append(std::span(rare).subspan(1));
    history.update(ledger, public_tokens);
    require(history.ids.size() == shortlist::capacity && history.ids[0] == rare.back() &&
                std::ranges::find(history.ids, rare.front()) == history.ids.end(),
            "tail did not replace the oldest ID at capacity");
    ledger.append(std::span(rare).first(1));
    history.update(ledger, public_tokens);
    require(history.ids[1] == rare.front(), "evicted token could not re-enter the tail");
    const auto snapshot = history.ids;
    history.update(ledger, public_tokens);
    require(snapshot == history.ids, "re-reading a committed prefix changed the tail");

    shortlist::fill_fixed(base, 100);
    require(std::ranges::all_of(base, [](auto id) { return id == -1 || (id >= 0 && id < 100); }),
            "fixed candidate exceeds public vocabulary");
}
} // namespace

int main() {
    try {
        qualify();
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
