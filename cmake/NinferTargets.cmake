# Internal headers are private to each compile owner. External headers come from
# the dependency targets (or a component-local include for bundled C sources).
function(ninfer_internal_includes target)
  target_include_directories(${target} PRIVATE
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/src
    ${PROJECT_BINARY_DIR}/generated)
endfunction()

function(ninfer_cuda_library target)
  set_target_properties(${target} PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON)
  target_compile_options(${target} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
endfunction()

function(ninfer_cuda_non_rdc_archive target)
  set_target_properties(${target} PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    CUDA_SEPARABLE_COMPILATION OFF
    CUDA_RESOLVE_DEVICE_SYMBOLS OFF)
  target_compile_options(${target} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
endfunction()

function(ninfer_sycl_library target)
  target_compile_options(${target} PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-fsycl>
    $<$<COMPILE_LANGUAGE:CXX>:-fsycl-targets=${NINFER_SYCL_TARGET}>)
  # Propagate AOT device-link flags (including >4 GiB stateless addressing for contiguous
  # weight arenas and automatic 128/256-GRF selection for spill-free ESIMD XMX kernels)
  # to linked consumers without leaking -fsycl compile flags to host C++ TUs.
  target_link_options(${target} PUBLIC
    -fsycl
    -fsycl-targets=${NINFER_SYCL_TARGET}
    "SHELL:-Xs \"-options -cl-intel-greater-than-4GB-buffer-required -options -ze-intel-enable-auto-large-GRF-mode\"")
  target_link_libraries(${target} PRIVATE IntelSYCL::SYCL_CXX)
endfunction()
