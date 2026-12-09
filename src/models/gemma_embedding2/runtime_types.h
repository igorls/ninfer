#pragma once

#include "models/gemma_embedding2/definition.h"
#include "models/gemma_embedding2/frontend.h"
#include "models/gemma_embedding2/program.h"

namespace ninfer::models::gemma_embedding2 {

struct RuntimeTypes {
    using ModelDefinition = gemma_embedding2::ModelDefinition;
    using Frontend        = gemma_embedding2::Frontend;
    using Program         = gemma_embedding2::Program;
};

} // namespace ninfer::models::gemma_embedding2
