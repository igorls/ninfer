if(NOT (CMAKE_SYSTEM_NAME STREQUAL "Linux" OR WIN32) OR
   NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|AMD64)$")
  message(FATAL_ERROR "NInfer CPU execution requires Linux or Windows x86-64")
endif()

add_library(ninfer_cpu ${NINFER_LIBRARY_TYPE}
  cpu/system.cpp
  cpu/task_pool.cpp
)
ninfer_internal_includes(ninfer_cpu)
target_link_libraries(ninfer_cpu PRIVATE ninfer::hwloc Threads::Threads)

if(WIN32)
  set(ninfer_io_sources io/file_windows.cpp io/read_queue_windows.cpp io/windows_calls.cpp)
else()
  set(ninfer_io_sources io/file.cpp io/read_queue.cpp)
endif()

if(NINFER_TARGET STREQUAL "rtx5090")
  add_library(ninfer_cpu_executor ${NINFER_LIBRARY_TYPE} cpu/executor.cpp cpu/x86.cpp)
  ninfer_internal_includes(ninfer_cpu_executor)
  target_link_libraries(ninfer_cpu_executor PUBLIC ninfer_cpu)
endif()

add_library(ninfer_core ${NINFER_LIBRARY_TYPE}
  arena.cpp
  buffer.cpp
  memory.cpp
  transfer.cpp
  dtype.cpp
  nf4.cpp
  u4z8.cpp
  ${ninfer_io_sources}
  gdn_replay_records.cpp
  kda_replay_records.cpp
  cyclic_kv_cache.cpp
  context_pool.cpp
  paged_kv_cache.cpp
  paged_kv_geometry.cpp
  linear_attention_state.cpp
  state_image.cpp
  layout.cpp
  tensor.cpp
  weight_view.cpp
  weight_bank.cpp
)
ninfer_internal_includes(ninfer_core)
if(NINFER_BACKEND_CUDA)
  target_sources(ninfer_core PRIVATE
    buffer.cu
    transfer.cu
    device.cu
    device_memory.cpp
    expert_cache.cpp
    decode_graph.cpp
    decode_graph.cu
  )
  ninfer_cuda_library(ninfer_core)
  target_link_libraries(ninfer_core PUBLIC ninfer_cpu CUDA::cudart CUDA::nvtx3 Threads::Threads)
elseif(NINFER_BACKEND_SYCL)
  target_sources(ninfer_core PRIVATE
    sycl/buffer.cpp
    sycl/transfer.cpp
    sycl/device.cpp
    sycl/device_memory.cpp
    sycl/decode_graph.cpp
  )
  ninfer_sycl_library(ninfer_core)
  target_link_libraries(ninfer_core PUBLIC ninfer_cpu Threads::Threads)
  if(WIN32)
    target_link_libraries(ninfer_core PRIVATE dxgi)
  endif()
endif()
# NVML (CUDA) / Level Zero Sysman (SYCL) are loaded at run time so fallback works cleanly.
target_link_libraries(ninfer_core PRIVATE ${CMAKE_DL_LIBS})
if(NOT WIN32)
  target_link_libraries(ninfer_core PRIVATE PkgConfig::URING)
endif()
