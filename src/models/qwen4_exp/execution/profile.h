#pragma once

#include "models/qwen4_exp/config.h"
#include "models/qwen4_exp/dflash2/drafter.h"
#include "models/common/weights.h"
#include "models/qwen4_exp/ple/parameters.h"
#include "ninfer/ops/moe.h"
#include "ninfer/ops/gated_residual.h"
#include "models/common/moe/weights.h"

#include <memory>
#include <variant>

namespace ninfer::models::qwen4_exp {
class ModelDefinition;
struct RankPlan;

namespace execution {
struct GdnProfile {
    ops::ProjectionProfile input, control;
    std::array<std::int32_t, 2> input_rows;
    ops::LinearProfile output;
};

struct MainQsaProjectionProfile {
    ops::LinearProfile query_gate, kv_index;
    std::array<std::int32_t, 2> query_gate_rows;
    std::array<std::int32_t, 4> kv_index_rows;
};

struct PackedQsaProjectionProfile {
    ops::LinearProfile qgkv, index;
    std::array<std::int32_t, 4> qgkv_rows;
    std::array<std::int32_t, 2> index_rows;
};

struct QsaProfile {
    std::variant<MainQsaProjectionProfile, ops::LinearProfile, PackedQsaProjectionProfile> input;
    std::array<std::int32_t, 6> output_rows;
    ops::LinearProfile output;
};

struct MoeProfile {
    ops::MoeProfile math;
    ExpertBankId bank;
    ops::ExpertActivationCalibration activation_calibration;
    ops::ExpertSubsetKind subset = ops::ExpertSubsetKind::All;
};

using HcMixProfile      = std::variant<ops::HcBf16MixProfile, ops::HcFp8MixProfile>;
using HcFinalMixProfile = std::variant<ops::HcBf16FinalMixProfile, ops::HcFp8FinalMixProfile>;

struct BlockProfile {
    HcMixProfile attention_hc, moe_hc;
    std::variant<GdnProfile, QsaProfile> mixer;
    MoeProfile moe;
};

struct TextProfile {
    std::vector<BlockProfile> layers;
    HcFinalMixProfile final_hc;
    ops::ProjectionProfile ple;
    ops::LinearProfile head;
};

struct MtpHistoryProfile {
    HcFinalMixProfile mix;
    std::variant<ops::LinearProfile, PackedQsaProjectionProfile> input;
    std::array<std::int32_t, 3> output_rows;
};

struct MtpProfile {
    ops::LinearProfile fc_embedding, fc_hidden, head;
    BlockProfile layer;
    HcFinalMixProfile final_hc;
    MtpHistoryProfile history;
    bool runtime_shortlist = false;
};

// Immutable, address-free descriptions of the selected actual representations.
struct BankLayout {
    WeightBankLayout gate_up, down;
};

struct ModelProfile {
    Config config;
    ple::Placement ple_placement = ple::Placement::Disk;

    struct LocalGeometry {
        GdnConfig gdn;
        QsaConfig qsa;
        std::uint32_t vocabulary_begin = 0, vocabulary = 0;
        std::uint32_t rank = 0, size = 1;
    } local;

    LoadOptions options;
    std::uint32_t public_tokens;
    std::uint32_t control_token_limit = 0;
    TextProfile text;
    std::optional<MtpProfile> mtp;
    std::optional<dflash2::DrafterProfile> dflash2;
    std::optional<qwen::VisionProfile> vision;
    std::vector<BankLayout> banks;
};

[[nodiscard]] std::shared_ptr<const ModelProfile>
describe_model(const ModelDefinition&, ple::Placement = ple::Placement::Disk);
[[nodiscard]] std::shared_ptr<const ModelProfile>
describe_model(const ModelDefinition&, std::span<const BoundWeight>,
               std::span<const moe::ExpertDescription>, const RankPlan&);
[[nodiscard]] std::size_t qsa_projection_workspace_bytes(const QsaProfile&, std::int32_t first,
                                                         std::int32_t last);
} // namespace execution
} // namespace ninfer::models::qwen4_exp
