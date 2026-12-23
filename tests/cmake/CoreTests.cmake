# This target deliberately receives no src/, CUDA, artifact, kernel, or target
# include root. It proves that the public product headers stand alone.
add_executable(ninfer_public_api_test "${CMAKE_CURRENT_LIST_DIR}/../test_public_api.cpp")
target_include_directories(ninfer_public_api_test PRIVATE ${PROJECT_SOURCE_DIR}/include)
add_test(NAME ninfer_public_api_test COMMAND ninfer_public_api_test)

foreach(part IN ITEMS system task_pool)
  ninfer_add_test(ninfer_cpu_${part}_test
    SOURCES "${CMAKE_CURRENT_LIST_DIR}/../cpu/test_${part}.cpp"
    LIBRARIES ninfer_cpu)
  set_tests_properties(ninfer_cpu_${part}_test PROPERTIES TIMEOUT 30)
endforeach()

if(NINFER_TARGET STREQUAL "rtx5090")
  foreach(part IN ITEMS x86 executor)
    ninfer_add_test(ninfer_cpu_${part}_test
      SOURCES "${CMAKE_CURRENT_LIST_DIR}/../cpu/test_${part}.cpp"
      LIBRARIES ninfer_cpu_executor)
    set_tests_properties(ninfer_cpu_${part}_test PROPERTIES TIMEOUT 30)
  endforeach()
  ninfer_add_test(ninfer_cpu_tensor_test
    SOURCES "${CMAKE_CURRENT_LIST_DIR}/../cpu/test_tensor.cpp"
    LIBRARIES ninfer_core ninfer_cpu_executor)
endif()

ninfer_add_test(ninfer_device_test       SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_device.cpp"
  LIBRARIES ninfer_core)

if(NINFER_BACKEND_CUDA)
  set_tests_properties(ninfer_device_test PROPERTIES
    ENVIRONMENT_MODIFICATION "NINFER_CUDA_SYNC=unset:")
  set(sync_modes spin blocking yield auto)
  set(sync_flags 1 4 2 0)
  foreach(mode flags IN ZIP_LISTS sync_modes sync_flags)
    add_test(NAME ninfer_device_sync_${mode}_test COMMAND ninfer_device_test ${flags})
    set_tests_properties(ninfer_device_sync_${mode}_test PROPERTIES
      ENVIRONMENT "NINFER_CUDA_SYNC=${mode}" SKIP_RETURN_CODE 77)
  endforeach()
  add_test(NAME ninfer_device_sync_invalid_test COMMAND ninfer_device_test --invalid-sync)
  set_tests_properties(ninfer_device_sync_invalid_test PROPERTIES
    ENVIRONMENT "NINFER_CUDA_SYNC=invalid")
  # The empty value is set by `cmake -E env` for the child only: CTest applies ENVIRONMENT to its
  # own process, and on Windows it fails to remove an empty variable afterwards, so every later test
  # would inherit NINFER_CUDA_SYNC="".
  add_test(NAME ninfer_device_sync_empty_test
    COMMAND ${CMAKE_COMMAND} -E env NINFER_CUDA_SYNC= $<TARGET_FILE:ninfer_device_test> --invalid-sync)

  ninfer_add_test(ninfer_decode_graph_test SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_decode_graph.cu"
    LIBRARIES ninfer_core)
elseif(NINFER_BACKEND_SYCL)
  ninfer_add_test(ninfer_sycl_decode_graph_test
    SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_sycl_decode_graph.cpp"
    LIBRARIES ninfer_core)
  ninfer_sycl_library(ninfer_sycl_decode_graph_test)
endif()

ninfer_add_test(ninfer_device_memory_test SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_device_memory.cpp"
  LIBRARIES ninfer_core)

ninfer_add_test(ninfer_wide_multiply_test SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_wide_multiply.cpp")

ninfer_add_test(ninfer_tensor_test       SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_tensor.cpp"
  LIBRARIES ninfer_core)

ninfer_add_test(ninfer_memory_test SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_memory.cpp"
  LIBRARIES ninfer_core)

ninfer_add_test(ninfer_u4z8_test SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_u4z8.cpp"
  LIBRARIES ninfer_core)

ninfer_add_test(ninfer_nf4_test SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_nf4.cpp"
  LIBRARIES ninfer_core)
add_test(NAME ninfer_nf4_exact_test
  COMMAND ${Python3_EXECUTABLE} -B "${CMAKE_CURRENT_LIST_DIR}/../test_nf4_exact.py"
    $<TARGET_FILE:ninfer_nf4_test>)

ninfer_add_test(ninfer_read_queue_test SOURCES "${CMAKE_CURRENT_LIST_DIR}/../io/test_read_queue.cpp"
  LIBRARIES ninfer_core)
if(NOT WIN32)
  target_link_libraries(ninfer_read_queue_test PRIVATE PkgConfig::URING)
  ninfer_test_interpose(ninfer_read_queue_test io_uring_submit)
endif()
set_tests_properties(ninfer_read_queue_test PROPERTIES TIMEOUT 30)

ninfer_add_test(ninfer_arena_test        SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_arena.cpp"
  LIBRARIES ninfer_core)

ninfer_add_test(ninfer_context_pool_test SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_context_pool.cpp"
  LIBRARIES ninfer_core)

ninfer_add_test(ninfer_state_store_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_state_store.cpp"
  LIBRARIES ninfer_core)

ninfer_add_test(ninfer_replay_records_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_replay_records.cpp"
  LIBRARIES ninfer_core)

set_tests_properties(
  ninfer_device_test
  ninfer_arena_test
  ninfer_state_store_test
  PROPERTIES SKIP_RETURN_CODE 77)
if(NINFER_BACKEND_CUDA)
  set_tests_properties(ninfer_decode_graph_test PROPERTIES SKIP_RETURN_CODE 77)
elseif(NINFER_BACKEND_SYCL)
  set_tests_properties(ninfer_sycl_decode_graph_test PROPERTIES SKIP_RETURN_CODE 77)
endif()

ninfer_add_test(ninfer_weight_bank_test SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_weight_bank.cpp"
  LIBRARIES ninfer_core)

if(NINFER_BACKEND_CUDA)
  ninfer_add_test(ninfer_expert_cache_test
    SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_expert_cache.cu"
    LIBRARIES ninfer_core)
  set_tests_properties(ninfer_expert_cache_test PROPERTIES TIMEOUT 60)

  if(NOT WIN32)
    target_sources(ninfer_expert_cache_test PRIVATE
      "${CMAKE_CURRENT_LIST_DIR}/../expert_cache_cuda_errors.cpp")
    ninfer_test_interpose(ninfer_expert_cache_test
      cudaEventRecord cudaMemcpyAsync cudaMemcpyBatchAsync cudaStreamSynchronize cudaStreamWaitEvent
      cudaFree cudaFreeHost)
  endif()
endif()
