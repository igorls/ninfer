# Compile policy is owned here; each semantic family explicitly contributes sources.
add_library(ninfer_ops ${NINFER_LIBRARY_TYPE})
ninfer_internal_includes(ninfer_ops)
target_compile_definitions(ninfer_ops PUBLIC
  NINFER_ENABLE_INKLING2=$<BOOL:${NINFER_ENABLE_INKLING2}>
  NINFER_ENABLE_GLM5NEXT_OPS=$<BOOL:${NINFER_ENABLE_GLM5NEXT_OPS}>
  NINFER_ENABLE_Q5_Q6=$<BOOL:${NINFER_ENABLE_Q5_Q6}>
  NINFER_ENABLE_QWEN3_5=$<BOOL:${NINFER_ENABLE_QWEN3_5}>
  NINFER_ENABLE_QWEN4_EXP=$<BOOL:${NINFER_ENABLE_QWEN4_EXP}>
  NINFER_ENABLE_GEMMA_EMBEDDING2=$<BOOL:${NINFER_ENABLE_GEMMA_EMBEDDING2}>)

if(NINFER_BACKEND_CUDA)
  ninfer_cuda_library(ninfer_ops)
  target_link_libraries(ninfer_ops PUBLIC ninfer_core PRIVATE ninfer_ops_non_rdc)

  # Non-RDC kernels keep instruction and register-allocation choices within one translation unit.
  # This private PIC archive joins the shared library through host launchers.
  add_library(ninfer_ops_non_rdc STATIC)
  ninfer_internal_includes(ninfer_ops_non_rdc)
  ninfer_cuda_non_rdc_archive(ninfer_ops_non_rdc)
  target_link_libraries(ninfer_ops_non_rdc PRIVATE ninfer_core CUDA::cudart CUDA::cuda_driver)
  target_compile_definitions(ninfer_ops_non_rdc PRIVATE
    NINFER_ENABLE_INKLING2=$<BOOL:${NINFER_ENABLE_INKLING2}>
    NINFER_ENABLE_GLM5NEXT_OPS=$<BOOL:${NINFER_ENABLE_GLM5NEXT_OPS}>
    NINFER_ENABLE_Q5_Q6=$<BOOL:${NINFER_ENABLE_Q5_Q6}>
    NINFER_ENABLE_QWEN3_5=$<BOOL:${NINFER_ENABLE_QWEN3_5}>
    NINFER_ENABLE_QWEN4_EXP=$<BOOL:${NINFER_ENABLE_QWEN4_EXP}>
    NINFER_ENABLE_GEMMA_EMBEDDING2=$<BOOL:${NINFER_ENABLE_GEMMA_EMBEDDING2}>)

  target_sources(ninfer_ops PRIVATE weight_input.cpp)
  include("${CMAKE_CURRENT_LIST_DIR}/collective/sources.cmake")
  include("${CMAKE_CURRENT_LIST_DIR}/common/sources.cmake")
  include("${CMAKE_CURRENT_LIST_DIR}/elementwise/sources.cmake")
  include("${CMAKE_CURRENT_LIST_DIR}/indexing/sources.cmake")
  include("${CMAKE_CURRENT_LIST_DIR}/embedding/sources.cmake")
  include("${CMAKE_CURRENT_LIST_DIR}/reduction/sources.cmake")
  include("${CMAKE_CURRENT_LIST_DIR}/sampling/sources.cmake")
  include("${CMAKE_CURRENT_LIST_DIR}/sequence/sources.cmake")
  # Also used by the Muse Glimmer assistant in builds without Qwen3.5 and GLM.
  include("${CMAKE_CURRENT_LIST_DIR}/dynamic_grouped_conv/sources.cmake")
  include("${CMAKE_CURRENT_LIST_DIR}/gated_residual/sources.cmake")
  if(NINFER_ENABLE_GLM5NEXT_OPS)
    include("${CMAKE_CURRENT_LIST_DIR}/hyper_connection/sources.cmake")
    include("${CMAKE_CURRENT_LIST_DIR}/mhc/sources.cmake")
  endif()
  if(NINFER_ENABLE_INKLING2)
    include("${CMAKE_CURRENT_LIST_DIR}/loop_message/sources.cmake")
    include("${CMAKE_CURRENT_LIST_DIR}/block_attn_res/sources.cmake")
    include("${CMAKE_CURRENT_LIST_DIR}/short_conv/sources.cmake")
  endif()
  include("${CMAKE_CURRENT_LIST_DIR}/kv_cache/sources.cmake")
  include("${CMAKE_CURRENT_LIST_DIR}/linear/sources.cmake")
  include("${CMAKE_CURRENT_LIST_DIR}/linear_attention/sources.cmake")
  include("${CMAKE_CURRENT_LIST_DIR}/ple/sources.cmake")
  include("${CMAKE_CURRENT_LIST_DIR}/overlay/sources.cmake")
  include("${CMAKE_CURRENT_LIST_DIR}/normalization/sources.cmake")
  include("${CMAKE_CURRENT_LIST_DIR}/pooling/sources.cmake")
  include("${CMAKE_CURRENT_LIST_DIR}/rope/sources.cmake")
  include("${CMAKE_CURRENT_LIST_DIR}/softmax_attention/sources.cmake")
  include("${CMAKE_CURRENT_LIST_DIR}/moe/sources.cmake")
elseif(NINFER_TARGET STREQUAL "arc_b70")
  ninfer_sycl_library(ninfer_ops)
  target_link_libraries(ninfer_ops PUBLIC ninfer_core)
  # Phase 1 base ops host utilities; Phase 2-4 SYCL op families register explicitly here.
  target_sources(ninfer_ops PRIVATE
    weight_input.cpp
    common/host/operands.cpp
    dynamic_grouped_conv/arc_b70/dynamic_grouped_conv.cpp
    kv_cache/arc_b70/kv_cache_append.cpp
    linear/topk/arc_b70/vocabulary_top16.cpp
    normalization/rmsnorm_pack_tail/arc_b70/rmsnorm_pack_tail.cpp
    rope/arc_b70/rmsnorm_rope.cpp
    softmax_attention/sliding_window/arc_b70/sliding_window_attention.cpp)
  include("${CMAKE_CURRENT_LIST_DIR}/elementwise/arc_b70/sources.cmake")
  include("${CMAKE_CURRENT_LIST_DIR}/embedding/arc_b70/sources.cmake")
  include("${CMAKE_CURRENT_LIST_DIR}/indexing/arc_b70/sources.cmake")
  include("${CMAKE_CURRENT_LIST_DIR}/linear/arc_b70/sources.cmake")
  include("${CMAKE_CURRENT_LIST_DIR}/normalization/arc_b70/sources.cmake")
  include("${CMAKE_CURRENT_LIST_DIR}/overlay/arc_b70/sources.cmake")
  include("${CMAKE_CURRENT_LIST_DIR}/sampling/arc_b70/sources.cmake")
  include("${CMAKE_CURRENT_LIST_DIR}/sequence/arc_b70/sources.cmake")
  include("${CMAKE_CURRENT_LIST_DIR}/softmax_attention/arc_b70/sources.cmake")
endif()
