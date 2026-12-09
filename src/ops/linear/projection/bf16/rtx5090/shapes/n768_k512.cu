#include "ops/linear/projection/bf16/bf16_shapes.h"

namespace ninfer::ops::detail {

// GemmaEmbedding2 output_proj [768, 512]: shares K=512 small-N kernels with [512, 512].
Bf16Launch select_bf16_n768_k512(std::int32_t tokens) {
    return select_bf16_n512_k512(tokens);
}

} // namespace ninfer::ops::detail
