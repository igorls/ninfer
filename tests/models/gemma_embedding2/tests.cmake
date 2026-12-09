add_executable(ninfer_gemma_embedding2_test
  "${CMAKE_CURRENT_LIST_DIR}/test_gemma_embedding2.cpp")
ninfer_test_includes(ninfer_gemma_embedding2_test)
target_link_libraries(ninfer_gemma_embedding2_test PRIVATE
  ninfer_engine
  ninfer_model_execution
  ninfer_runtime_support
  ninfer::json)

add_test(NAME ninfer_gemma_embedding2_host_test
  COMMAND ninfer_gemma_embedding2_test --host)
set_tests_properties(ninfer_gemma_embedding2_host_test PROPERTIES
  ENVIRONMENT "CUDA_VISIBLE_DEVICES=")

add_test(NAME ninfer_gemma_embedding2_gpu_test
  COMMAND ninfer_gemma_embedding2_test --gpu)
set_tests_properties(ninfer_gemma_embedding2_gpu_test PROPERTIES
  SKIP_RETURN_CODE 77
  TIMEOUT 120
  LABELS "gpu")
