#pragma once

#include "ninfer/types.h"

#include <filesystem>
#include <optional>
#include <string_view>

namespace ninfer::models {

struct LoadOptions {
    EnginePurpose purpose          = EnginePurpose::Generation;
    bool vision                    = false;
    SpeculativeBackend speculative = SpeculativeBackend::None;
    ProposalHead proposal_head     = ProposalHead::Full;
    // Optional standalone companion draft model path (e.g. DFlash2 .ninfer).
    std::filesystem::path draft_model_path;
    // Startup-selected static YaRN RoPE factor; it changes the model's rotary mathematics.
    std::optional<float> yarn_factor;

    bool operator==(const LoadOptions&) const = default;

    [[nodiscard]] bool mtp() const noexcept { return speculative == SpeculativeBackend::Mtp; }

    [[nodiscard]] bool dflash() const noexcept { return speculative == SpeculativeBackend::DFlash; }

    [[nodiscard]] bool dflash2() const noexcept {
        return speculative == SpeculativeBackend::DFlash2;
    }

    [[nodiscard]] bool dspark() const noexcept {
        return speculative == SpeculativeBackend::DSpark;
    }

    [[nodiscard]] bool masked_draft() const noexcept { return dflash() || dflash2(); }

    [[nodiscard]] bool proposal_enabled() const noexcept {
        return purpose == EnginePurpose::Generation && speculative != SpeculativeBackend::None &&
               proposal_head == ProposalHead::Optimized;
    }

    [[nodiscard]] std::string_view speculative_component() const noexcept {
        switch (speculative) {
        case SpeculativeBackend::None:
            return {};
        case SpeculativeBackend::Mtp:
            return "mtp";
        case SpeculativeBackend::DFlash:
            return "dflash";
        case SpeculativeBackend::DFlash2:
            return "dflash2";
        case SpeculativeBackend::DSpark:
            return "dspark";
        }
        return {};
    }
};

[[nodiscard]] constexpr bool is_masked_draft_backend(SpeculativeBackend backend) noexcept {
    return backend == SpeculativeBackend::DFlash || backend == SpeculativeBackend::DFlash2;
}

[[nodiscard]] inline LoadOptions load_options(const EngineOptions& options) {
    return {.purpose          = options.purpose,
            .vision           = options.enable_vision,
            .speculative      = options.speculative.backend,
            .proposal_head    = options.speculative.proposal_head,
            .draft_model_path = options.speculative.draft_model_path,
            .yarn_factor      = options.yarn_factor};
}

} // namespace ninfer::models
