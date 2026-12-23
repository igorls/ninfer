add_executable(ninfer cli/main.cpp)
ninfer_internal_includes(ninfer)
target_link_libraries(ninfer PRIVATE
  ninfer_engine
  ninfer_product_config
  ninfer_product_logging
  ninfer_product_prompt_input)

if(NINFER_ENABLE_DISTRIBUTED)
  add_executable(ninfer-worker worker/main.cpp)
  ninfer_internal_includes(ninfer-worker)
  target_link_libraries(ninfer-worker PRIVATE ninfer_engine ninfer_runtime_distributed)
endif()

add_executable(ninfer-serve serve/main.cpp)
ninfer_internal_includes(ninfer-serve)
target_link_libraries(ninfer-serve PRIVATE ninfer_serve ninfer_product_logging)

add_subdirectory(ninfer-supervisor)
if(WIN32)
  enable_language(RC)
  configure_file(windows/app.rc.in windows/app.rc @ONLY)
  foreach(app IN ITEMS ninfer ninfer-serve ninfer-supervisor)
    target_sources(${app} PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/windows/app.rc")
  endforeach()
  set(CMAKE_INSTALL_SYSTEM_RUNTIME_LIBS_SKIP TRUE)
  if(CMAKE_CXX_COMPILER_ID MATCHES "IntelLLVM")
    # CMake's InstallRequiredSystemLibraries probes removed classic ICC DLLs
    # (cilkrts20.dll, libchkp.dll, etc.) whenever the compiler ID matches Intel*.
    set(CMAKE_INSTALL_SYSTEM_RUNTIME_LIBS_NO_WARNINGS TRUE)
  endif()
  include(InstallRequiredSystemLibraries)
  get_filename_component(ninfer_linker_dir "${CMAKE_LINKER}" DIRECTORY)
  find_program(NINFER_DUMPBIN_EXECUTABLE
    NAMES dumpbin
    HINTS "${ninfer_linker_dir}" ENV VCToolsInstallDir
    PATH_SUFFIXES bin/Hostx64/x64)
  if(NOT NINFER_DUMPBIN_EXECUTABLE)
    set(NINFER_DUMPBIN_EXECUTABLE "${ninfer_linker_dir}/dumpbin.exe")
  endif()
  file(GENERATE OUTPUT "${PROJECT_BINARY_DIR}/windows-package-$<CONFIG>.cmake" CONTENT
"set(NINFER_EXECUTABLES [==[$<TARGET_FILE:ninfer-supervisor>;$<TARGET_FILE:ninfer-serve>;$<TARGET_FILE:ninfer>]==])
set(NINFER_RUNTIME_DIRS [==[${NINFER_RUNTIME_DLL_DIRS}]==])
set(NINFER_HWLOC_LICENSE [==[${HWLOC_LICENSE_FILE}]==])
set(NINFER_JPEG_NOTICES [==[${JPEG_LICENSE_FILE};${JPEG_IJG_NOTICE_FILE}]==])
set(NINFER_MSVC_RUNTIME [==[${CMAKE_INSTALL_SYSTEM_RUNTIME_LIBS}]==])
set(CMAKE_GET_RUNTIME_DEPENDENCIES_PLATFORM windows+pe)
set(CMAKE_GET_RUNTIME_DEPENDENCIES_TOOL dumpbin)
set(CMAKE_GET_RUNTIME_DEPENDENCIES_COMMAND [==[${NINFER_DUMPBIN_EXECUTABLE}]==])
include([==[${PROJECT_SOURCE_DIR}/scripts/windows/package.cmake]==])
")
endif()

add_executable(ninfer-perplexity
  perplexity/main.cpp
  perplexity/options.cpp
  perplexity/report.cpp
  perplexity/corpus.cpp
  perplexity/evaluation.cpp
  perplexity/reference.cpp)
ninfer_internal_includes(ninfer-perplexity)
target_link_libraries(ninfer-perplexity PRIVATE
  ninfer_engine ninfer_product_config ninfer_product_logging ninfer::json)

add_executable(ninfer-reasoning-collect reasoning-collect/main.cpp)
ninfer_internal_includes(ninfer-reasoning-collect)
target_link_libraries(ninfer-reasoning-collect PRIVATE ninfer_engine ninfer::json)

add_executable(ninfer-hidden-export hidden-export/main.cpp)
ninfer_internal_includes(ninfer-hidden-export)
target_link_libraries(ninfer-hidden-export PRIVATE ninfer_engine ninfer::json)
