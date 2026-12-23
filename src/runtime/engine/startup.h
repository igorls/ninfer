#pragma once

#include "runtime/engine/instance.h"
#include "runtime/engine/embedding_core.h"
#include "runtime/engine/context_cache/context_cost.h"
#if NINFER_ENABLE_GEMMA_EMBEDDING2
#    include "models/gemma_embedding2/runtime_types.h"
#endif
#if NINFER_ENABLE_QWEN3_5
#    include "models/qwen3_5/runtime_types.h"
#endif
#if NINFER_ENABLE_QWEN4_EXP
#    include "models/qwen4_exp/runtime_types.h"
#endif
#include "models/muse_glimmer/runtime_types.h"
#if NINFER_ENABLE_INKLING2
#    include "models/inkling2/runtime_types.h"
#endif

#include <variant>

namespace ninfer::runtime {

[[nodiscard]] SessionEpoch next_session_epoch() noexcept;

[[nodiscard]] EngineOptions normalize_engine_options(EngineOptions options);

// Finite architecture dispatch ends at Engine startup; inner execution remains statically typed.
using ActiveModel = std::variant<
#if NINFER_ENABLE_QWEN3_5
    std::unique_ptr<InferenceInstance<models::qwen3_5::RuntimeTypes>>,
#endif
#if NINFER_ENABLE_INKLING2
    std::unique_ptr<InferenceInstance<models::inkling2::RuntimeTypes>>,
#endif
#if NINFER_ENABLE_QWEN4_EXP
    std::unique_ptr<InferenceInstance<models::qwen4_exp::RuntimeTypes>>,
#endif
#if NINFER_ENABLE_GEMMA_EMBEDDING2
    std::unique_ptr<EmbeddingInstance<models::gemma_embedding2::RuntimeTypes>>,
#endif
    std::unique_ptr<InferenceInstance<models::muse_glimmer::RuntimeTypes>>>;

struct ConstructedModel {
    ActiveModel instance;
    LoadSummary load;
    ContextMachineCostModel context_cost;
};

[[nodiscard]] ConstructedModel construct_model(EngineOptions&);

} // namespace ninfer::runtime
