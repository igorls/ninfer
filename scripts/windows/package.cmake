cmake_minimum_required(VERSION 3.28)
if(POLICY CMP0207)
  cmake_policy(SET CMP0207 NEW)
endif()
if(NOT DEFINED DESTINATION)
  message(FATAL_ERROR "Pass -DDESTINATION=<app directory>")
endif()
file(MAKE_DIRECTORY "${DESTINATION}")
file(GET_RUNTIME_DEPENDENCIES
  EXECUTABLES ${NINFER_EXECUTABLES}
  DIRECTORIES ${NINFER_RUNTIME_DIRS}
  RESOLVED_DEPENDENCIES_VAR dependencies
  UNRESOLVED_DEPENDENCIES_VAR unresolved
  PRE_EXCLUDE_REGEXES "^[Aa][Pp][Ii]-[Mm][Ss]-" "^[Ee][Xx][Tt]-[Mm][Ss]-"
  POST_EXCLUDE_REGEXES "[/\\][Ww][Ii][Nn][Dd][Oo][Ww][Ss][/\\]")
if(unresolved)
  message(FATAL_ERROR "Missing runtime DLLs: ${unresolved}")
endif()
set(extra_runtime_dlls "")
set(has_sycl_runtime FALSE)
foreach(dep IN LISTS dependencies)
  get_filename_component(dep_name "${dep}" NAME)
  if(dep_name MATCHES "^[Ss][Yy][Cc][Ll][0-9]*\\.dll$")
    set(has_sycl_runtime TRUE)
  endif()
endforeach()
if(has_sycl_runtime)
  # Intel SYCL/UR loads adapter, UMF, and JIT DLLs dynamically via LoadLibrary,
  # so dumpbin PE import discovery does not list them.
  foreach(dll IN ITEMS
      ur_loader.dll
      ur_adapter_level_zero.dll
      ur_adapter_level_zero_v2.dll
      ur_adapter_opencl.dll
      umf.dll
      sycl-jit.dll
      svml_dispmd.dll
      xptifw.dll)
    foreach(dir IN LISTS NINFER_RUNTIME_DIRS)
      if(EXISTS "${dir}/${dll}")
        list(APPEND extra_runtime_dlls "${dir}/${dll}")
        break()
      endif()
    endforeach()
  endforeach()
  list(REMOVE_DUPLICATES extra_runtime_dlls)
endif()
file(COPY ${NINFER_EXECUTABLES} ${dependencies} ${extra_runtime_dlls} ${NINFER_MSVC_RUNTIME} DESTINATION "${DESTINATION}")
file(MAKE_DIRECTORY "${DESTINATION}/licenses/hwloc")
file(COPY "${NINFER_HWLOC_LICENSE}" DESTINATION "${DESTINATION}/licenses/hwloc")
file(MAKE_DIRECTORY "${DESTINATION}/licenses/libjpeg-turbo")
file(COPY ${NINFER_JPEG_NOTICES} DESTINATION "${DESTINATION}/licenses/libjpeg-turbo")
file(WRITE "${DESTINATION}/licenses/libjpeg-turbo/NOTICE.txt"
  "This software is based in part on the work of the Independent JPEG Group.\n")
message(STATUS "Packaged Windows applications and runtime DLLs in ${DESTINATION}")
