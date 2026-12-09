add_library(ninfer_op_suite STATIC "${CMAKE_CURRENT_LIST_DIR}/suite.cpp")
ninfer_test_includes(ninfer_op_suite)
ninfer_op_oracle_options(ninfer_op_suite)
target_link_libraries(ninfer_op_suite PUBLIC ninfer_core)

set(ninfer_op_tests
  add_bias
  gelu
  silu_mul
  residual_add
  sum_contributions
  sigmoid_mul
  rmsnorm_pack_tail
  l2norm
  kimi_delta_attention
  causal_conv1d_silu
  layer_norm
  embedding
  embedding_ops
  rope
  embedding_interpolate_add
  scalar
  cast
  prepare_ragged_prefix
  scatter
  scatter_bf16_batch
  target_logprobs
  candidate_logprobs
  position
  scatter_columns
  scatter_state_fields
  prepare_causal_pairs
  prepare_verify
  substitute_proposals)
foreach(op IN LISTS ninfer_op_tests)
  ninfer_add_op_test(ninfer_${op}_test
    SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_${op}.cpp"
    LIBRARIES ninfer_ops)
endforeach()

include("${CMAKE_CURRENT_LIST_DIR}/linear_topk/tests.cmake")

ninfer_add_op_test(ninfer_softmax_attention_test
  PROCESSORS 2 COST 80
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/softmax_attention/main.cpp"
          "${CMAKE_CURRENT_LIST_DIR}/softmax_attention/causal_cache.cpp"
          "${CMAKE_CURRENT_LIST_DIR}/softmax_attention/causal/cache.cpp"
          "${CMAKE_CURRENT_LIST_DIR}/softmax_attention/causal/device_cache.cpp"
          "${CMAKE_CURRENT_LIST_DIR}/softmax_attention/causal/oracle.cpp"
          "${CMAKE_CURRENT_LIST_DIR}/softmax_attention/causal/runner.cpp"
          "${CMAKE_CURRENT_LIST_DIR}/softmax_attention/causal/cases.cpp"

          "${CMAKE_CURRENT_LIST_DIR}/softmax_attention/plain_and_packed.cpp"
          "${CMAKE_CURRENT_LIST_DIR}/softmax_attention/context.cpp"
  LIBRARIES ninfer_ops)

ninfer_add_op_test(ninfer_sliding_window_attention_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_sliding_window_attention.cpp"
  LIBRARIES ninfer_ops)

ninfer_add_op_test(ninfer_kv_cache_append_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/kv_cache/append_main.cpp"
          "${CMAKE_CURRENT_LIST_DIR}/kv_cache/append_full.cpp"
          "${CMAKE_CURRENT_LIST_DIR}/kv_cache/append_prefix.cpp"
  LIBRARIES ninfer_ops)

ninfer_add_op_test(ninfer_rmsnorm_rope_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_rmsnorm_rope.cpp"
  LIBRARIES ninfer_ops)

ninfer_add_op_test(ninfer_context_kv_materialize_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_context_kv_materialize.cpp"
  LIBRARIES ninfer_ops)

add_test(NAME ninfer_kv_cache_append_nvfp4_test
  COMMAND ninfer_kv_cache_append_test --format nvfp4)

add_test(NAME ninfer_kv_cache_append_k8v4_test
  COMMAND ninfer_kv_cache_append_test --format k8v4)

set_tests_properties(
  ninfer_kv_cache_append_nvfp4_test
  ninfer_kv_cache_append_k8v4_test
  PROPERTIES SKIP_RETURN_CODE 77)

ninfer_add_op_test(ninfer_prepare_masked_block_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_prepare_masked_block.cpp"
  LIBRARIES ninfer_ops)

ninfer_add_test(ninfer_context_bucket_test SOURCES "${CMAKE_CURRENT_LIST_DIR}/context_bucket.cpp")
target_include_directories(ninfer_context_bucket_test PRIVATE ${PROJECT_SOURCE_DIR}/bench/ops)
set_tests_properties(ninfer_context_bucket_test PROPERTIES LABELS "ops")

ninfer_add_test(ninfer_graph_patch_check_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/graph_patch_check.cu"
  LIBRARIES ninfer_core)
set_tests_properties(ninfer_graph_patch_check_test PROPERTIES LABELS "ops" SKIP_RETURN_CODE 77)

# Upstream family suites whose case files have no flat fork equivalent. The elementwise,
# normalization and rope drivers register only those case files; sampling is upstream's
# vocabulary/candidate-selector suite plus the fork repetition cases.
include("${CMAKE_CURRENT_LIST_DIR}/elementwise/tests.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/normalization/tests.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/rope/tests.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/sampling/tests.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/loop_message/tests.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/block_attn_res/tests.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/short_conv/tests.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/softmax_attention/relative/tests.cmake")

include("${CMAKE_CURRENT_LIST_DIR}/moe/tests.cmake")

ninfer_add_op_test(ninfer_mtp_pack_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_mtp_pack.cpp"
  LIBRARIES ninfer_ops)

ninfer_add_op_test(ninfer_mtp_round_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_mtp_round.cpp"
  LIBRARIES ninfer_ops)

ninfer_add_op_test(ninfer_speculative_round_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_speculative_round.cpp"
  LIBRARIES ninfer_ops)

ninfer_add_op_test(ninfer_dynamic_grouped_conv_prepare_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_dynamic_grouped_conv_prepare.cpp"
  LIBRARIES ninfer_ops)

include("${CMAKE_CURRENT_LIST_DIR}/linear_dynamic_grouped_conv_add/tests.cmake")

include("${CMAKE_CURRENT_LIST_DIR}/linear/tests.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/softmax_attention/qsa/tests.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/linear_add/tests.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/linear_pair/tests.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/linear_swiglu/tests.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/hyper_connection/tests.cmake")

include("${CMAKE_CURRENT_LIST_DIR}/gdn_input_proj/tests.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/ple/tests.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/overlay/tests.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/linear_attention/gated_delta_net/tests.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/rmsnorm/tests.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/gdn_control/tests.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/gated_residual/tests.cmake")

target_link_libraries(ninfer_softmax_attention_test PRIVATE ninfer_op_suite)
target_link_libraries(ninfer_kv_cache_append_test PRIVATE ninfer_op_suite)

target_link_libraries(ninfer_qsa_sparse_gqa_test PRIVATE ninfer_op_suite)
target_link_libraries(ninfer_sliding_window_attention_test PRIVATE ninfer_op_suite)

include("${CMAKE_CURRENT_LIST_DIR}/quant/tests.cmake")

include("${CMAKE_CURRENT_LIST_DIR}/draft_helpers/tests.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/dflash2/tests.cmake")
