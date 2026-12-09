#pragma once

#include "core/tensor.h"
#include "core/weight.h"
#include <cuda_runtime.h>
#include <cstdint>

namespace ninfer::ops::detail {

void validate_geglu_geometry(QType qtype, std::int32_t gate_up_rows, std::int32_t input_rows);

void launch_bf16_geglu_n4096_k512(const Tensor& x, const Weight& w, Tensor& y,
                                  cudaStream_t stream);

} // namespace ninfer::ops::detail
