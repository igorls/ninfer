set(NINFER_TARGET rtx5090 CACHE STRING "NInfer execution target")
set_property(CACHE NINFER_TARGET PROPERTY STRINGS rtx5090 arc_b70)

if(DEFINED NINFER_CONFIGURED_TARGET AND
   NOT NINFER_CONFIGURED_TARGET STREQUAL NINFER_TARGET)
  message(FATAL_ERROR
    "This build directory belongs to ${NINFER_CONFIGURED_TARGET}; "
    "use a separate directory for ${NINFER_TARGET}")
endif()

set(NINFER_TARGET_RTX5090 0)
set(NINFER_TARGET_SPARK 0)
set(NINFER_TARGET_ARC_B70 0)
set(NINFER_BACKEND_CUDA 0)
set(NINFER_BACKEND_SYCL 0)
if(NINFER_TARGET STREQUAL "rtx5090")
  set(NINFER_TARGET_RTX5090 1)
  set(NINFER_BACKEND_CUDA 1)
  set(NINFER_CUDA_ARCHITECTURE 120a)
  set(NINFER_PROCESSOR_PATTERN "^(x86_64|amd64|AMD64)$")
elseif(NINFER_TARGET STREQUAL "arc_b70")
  set(NINFER_TARGET_ARC_B70 1)
  set(NINFER_BACKEND_SYCL 1)
  set(NINFER_SYCL_TARGET "intel_gpu_bmg_g31")
  set(NINFER_PROCESSOR_PATTERN "^(x86_64|amd64|AMD64)$")
else()
  message(FATAL_ERROR "Supported NINFER_TARGET values are rtx5090 and arc_b70; got '${NINFER_TARGET}'")
endif()

if(NINFER_BACKEND_CUDA)
  # CUDA compiler detection must see the selected architecture, not a host default.
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES ${NINFER_CUDA_ARCHITECTURE}
      CACHE STRING "CUDA architectures to build")
  endif()
endif()
function(ninfer_validate_cuda_architecture)
  if(NINFER_BACKEND_CUDA AND NOT CMAKE_CUDA_ARCHITECTURES STREQUAL NINFER_CUDA_ARCHITECTURE)
    message(FATAL_ERROR
      "${NINFER_TARGET} requires CMAKE_CUDA_ARCHITECTURES=${NINFER_CUDA_ARCHITECTURE}; "
      "got '${CMAKE_CUDA_ARCHITECTURES}'")
  endif()
endfunction()
ninfer_validate_cuda_architecture()

function(ninfer_validate_platform)
  # The toolchain file can change CUDA architectures during project() initialization.
  ninfer_validate_cuda_architecture()
  if(NINFER_BACKEND_SYCL AND NOT CMAKE_CXX_COMPILER_ID MATCHES "IntelLLVM")
    message(FATAL_ERROR
      "${NINFER_TARGET} requires the Intel oneAPI DPC++/C++ compiler (icx/icpx, IntelLLVM); "
      "got CMAKE_CXX_COMPILER_ID='${CMAKE_CXX_COMPILER_ID}'")
  endif()
  if(NOT (CMAKE_SYSTEM_NAME STREQUAL "Linux" OR
          (WIN32 AND (NINFER_TARGET_RTX5090 OR NINFER_TARGET_ARC_B70))) OR
     NOT CMAKE_SYSTEM_PROCESSOR MATCHES "${NINFER_PROCESSOR_PATTERN}")
    message(FATAL_ERROR
      "${NINFER_TARGET} does not support ${CMAKE_SYSTEM_NAME}/${CMAKE_SYSTEM_PROCESSOR}")
  endif()
  set(NINFER_CONFIGURED_TARGET ${NINFER_TARGET} CACHE INTERNAL "Configured NInfer target")
  configure_file(${PROJECT_SOURCE_DIR}/src/core/platform.h.in
    ${PROJECT_BINARY_DIR}/generated/core/target.h @ONLY)
  if(NINFER_BACKEND_CUDA)
    message(STATUS "NInfer target: ${NINFER_TARGET} (${CMAKE_SYSTEM_PROCESSOR}, sm_${NINFER_CUDA_ARCHITECTURE})")
  else()
    message(STATUS "NInfer target: ${NINFER_TARGET} (${CMAKE_SYSTEM_PROCESSOR}, SYCL ${NINFER_SYCL_TARGET})")
  endif()
endfunction()
