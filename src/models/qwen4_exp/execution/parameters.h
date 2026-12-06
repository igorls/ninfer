#pragma once

#include "models/qwen4_exp/execution/profile.h"
#include "models/qwen4_exp/dflash2/drafter.h"
#include "models/qwen4_exp/model.h"
#include "models/common/moe/execution.h"
#include "ninfer/ops/gated_residual.h"
#include "ninfer/ops/qsa.h"
#include "ninfer/ops/ple.h"

namespace ninfer::models::qwen4_exp::execution {
using LinearParameters  = ops::SingleProjectionWeight;
using HcMixWeights      = std::variant<ops::HcBf16MixWeights, ops::HcFp8MixWeights>;
using HcFinalMixWeights = std::variant<ops::HcBf16FinalMixWeights, ops::HcFp8FinalMixWeights>;

struct HcParameters {
    Tensor norm;
    HcMixWeights mix;
};

struct FinalHcParameters {
    Tensor norm;
    HcFinalMixWeights mix;
};

struct GdnParameters {
    ops::ProjectionWeights input, control;
    Tensor a_log, dt_bias, convolution, norm;
    LinearParameters output;
};

struct MainQsaProjection {
    LinearParameters query_gate, kv_index;
};

struct PackedQsaProjection { LinearParameters qgkv, index; };

struct QsaParameters {
    std::variant<MainQsaProjection, LinearParameters, PackedQsaProjection> input;
    ops::QsaPrepareParameters prepare;
    LinearParameters output;
};

struct QsaHistoryParameters {
    std::variant<LinearParameters, PackedQsaProjection> input;
    ops::QsaKvPrepareParameters prepare;
};

struct MtpHistoryParameters {
    HcFinalMixWeights mix;
    QsaHistoryParameters attention;
};

struct BlockParameters {
    HcParameters attention_hc, moe_hc;
    std::variant<GdnParameters, QsaParameters> mixer;
    moe::Parameters moe;
};

struct PleParameters {
    ops::ProjectionWeights projection;
    ops::PleGateParameters gate;
    Tensor convolution;
};

struct TextParameters {
    Weight embedding;
    LinearParameters head;
    FinalHcParameters final_hc;
    std::vector<BlockParameters> layers;
    PleParameters ple;
};

struct MtpParameters {
    Weight embedding;
    LinearParameters head, fc_embedding, fc_hidden;
    Tensor embedding_norm, hidden_norm;
    std::optional<Tensor> proposal_token_ids;
    std::uint32_t proposal_rows = 0;
    bool runtime_shortlist      = false;
    BlockParameters layer;
    FinalHcParameters final_hc;
    MtpHistoryParameters history;
};

class Parameters {
public:
    explicit Parameters(const ModelShard&, std::shared_ptr<const ModelProfile>);
    Parameters(const Parameters&)            = delete;
    Parameters& operator=(const Parameters&) = delete;
    const ModelShard& model;
    const std::shared_ptr<const ModelProfile> profile;
    TextParameters text;
    std::optional<MtpParameters> mtp;
    std::optional<dflash2::Qwen4DFlash2Drafter> dflash2_drafter;
    std::optional<qwen::VisionParameters> vision;
};
} // namespace ninfer::models::qwen4_exp::execution
