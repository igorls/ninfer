#include "ops/linear/projection/bf16/bf16_shapes.h"

namespace ninfer::ops::detail {

// GemmaEmbedding2 SWA packed QKV [2048, 512]: shares K=512 large-N kernels with [12288, 512].
Bf16Launch select_bf16_n2048_k512(std::int32_t tokens) {
    return select_bf16_n12288_k512(tokens);
}

} // namespace ninfer::ops::detail
