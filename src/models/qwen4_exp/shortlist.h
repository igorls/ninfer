#pragma once

#include "models/common/context/request_ledger.h"

#include <cstdint>
#include <span>
#include <vector>

namespace ninfer::models::qwen4_exp::shortlist {

inline constexpr int rows          = 32768;
inline constexpr int base_rows     = 28672;
inline constexpr int control_first = 248044;
inline constexpr int control_last  = 248076;
inline constexpr int fixed         = base_rows + control_last - control_first + 1;
inline constexpr int capacity      = rows - fixed;

void fill_fixed(std::span<TokenId, fixed>, std::uint32_t public_tokens);

// The ledger contains the prompt and committed output and survives preemption.
struct History {
    std::vector<TokenId> ids;
    void update(const context::RequestLedger&, std::uint32_t public_tokens);

private:
    std::vector<std::uint32_t> seen_;
    std::size_t frontier_ = 0, next_ = 0;
};

} // namespace ninfer::models::qwen4_exp::shortlist
