if(NINFER_BACKEND_CUDA)
  find_package(CUDAToolkit REQUIRED)
elseif(NINFER_BACKEND_SYCL)
  find_package(IntelSYCL REQUIRED)
endif()
find_package(Threads REQUIRED)
if(NINFER_ENABLE_DISTRIBUTED)
  find_path(NCCL_INCLUDE_DIR nccl.h REQUIRED)
  find_library(NCCL_LIBRARY NAMES nccl REQUIRED)
  add_library(ninfer::nccl UNKNOWN IMPORTED GLOBAL)
  set_target_properties(ninfer::nccl PROPERTIES
    IMPORTED_LOCATION "${NCCL_LIBRARY}"
    INTERFACE_INCLUDE_DIRECTORIES "${NCCL_INCLUDE_DIR}")
endif()

# Media decode needs FFmpeg and media acquisition needs libcurl. Linux resolves both through
# pkg-config. The Windows shared distributions (BtbN FFmpeg, a local libcurl install) ship MSVC
# import libraries whose .pc files describe MinGW link lines, so on Windows they are located
# from FFMPEG_ROOT and CURL_ROOT instead. Either way, consumers link ninfer::ffmpeg and
# ninfer::libcurl.
if(WIN32)
  # Release builds bundle FFmpeg, so the default is the LGPL distribution; never ship a GPL one.
  set(FFMPEG_ROOT
    "P:/third_party/ffmpeg-lgpl/ffmpeg-n9.0.2-3-ga5923073bf-win64-lgpl-shared-9.0"
    CACHE PATH "FFmpeg shared distribution root (include/, lib/, bin/)")
  find_path(FFMPEG_INCLUDE_DIR NAMES libavformat/avformat.h
    HINTS ${FFMPEG_ROOT}/include NO_DEFAULT_PATH)
  if(NOT FFMPEG_INCLUDE_DIR)
    message(FATAL_ERROR "FFmpeg headers not found under ${FFMPEG_ROOT}/include; set FFMPEG_ROOT")
  endif()
  set(ninfer_ffmpeg_libraries "")
  foreach(component IN ITEMS avformat avcodec avutil swscale swresample)
    string(TOUPPER ${component} upper)
    find_library(${upper}_LIBRARY NAMES ${component}
      HINTS ${FFMPEG_ROOT}/lib NO_DEFAULT_PATH)
    if(NOT ${upper}_LIBRARY)
      message(FATAL_ERROR "FFmpeg ${component} import library not found under ${FFMPEG_ROOT}/lib")
    endif()
    list(APPEND ninfer_ffmpeg_libraries ${${upper}_LIBRARY})
  endforeach()
  add_library(ninfer::ffmpeg INTERFACE IMPORTED GLOBAL)
  target_include_directories(ninfer::ffmpeg INTERFACE ${FFMPEG_INCLUDE_DIR})
  target_link_libraries(ninfer::ffmpeg INTERFACE ${ninfer_ffmpeg_libraries})
  message(STATUS "FFmpeg: ${FFMPEG_ROOT}")
else()
  find_package(PkgConfig REQUIRED)
  pkg_check_modules(FFMPEG REQUIRED IMPORTED_TARGET GLOBAL
    libavformat libavcodec libavutil libswscale libswresample)
  add_library(ninfer::ffmpeg ALIAS PkgConfig::FFMPEG)
endif()


if(WIN32)
  set(HWLOC_ROOT "" CACHE PATH "hwloc >= 2.5 shared distribution (include/, lib/, bin/)")
  find_path(HWLOC_INCLUDE_DIR NAMES hwloc.h HINTS "${HWLOC_ROOT}/include" REQUIRED)
  find_library(HWLOC_LIBRARY NAMES libhwloc hwloc HINTS "${HWLOC_ROOT}/lib" REQUIRED)
  find_file(HWLOC_LICENSE_FILE NAMES COPYING.txt COPYING LICENSE
    HINTS "${HWLOC_ROOT}" REQUIRED NO_DEFAULT_PATH)
  file(STRINGS "${HWLOC_INCLUDE_DIR}/hwloc.h" hwloc_version_line
    REGEX "^#define HWLOC_API_VERSION[ \t]+0x")
  string(REGEX MATCH "0x[0-9A-Fa-f]+" hwloc_version "${hwloc_version_line}")
  if(NOT hwloc_version OR hwloc_version LESS 0x00020500)
    message(FATAL_ERROR "hwloc >= 2.5 required under HWLOC_ROOT")
  endif()
  add_library(ninfer::hwloc INTERFACE IMPORTED GLOBAL)
  target_include_directories(ninfer::hwloc INTERFACE "${HWLOC_INCLUDE_DIR}")
  target_link_libraries(ninfer::hwloc INTERFACE "${HWLOC_LIBRARY}")
else()
  pkg_check_modules(HWLOC REQUIRED IMPORTED_TARGET GLOBAL hwloc>=2.5)
  pkg_check_modules(URING REQUIRED IMPORTED_TARGET GLOBAL liburing>=2.5)
  add_library(ninfer::hwloc ALIAS PkgConfig::HWLOC)
endif()

# Repository-pinned header dependencies. No configure-time downloads.
add_library(ninfer::json INTERFACE IMPORTED GLOBAL)
target_include_directories(ninfer::json INTERFACE
  ${PROJECT_SOURCE_DIR}/third_party)

if(NINFER_BUILD_ENGINE)
  set(JPEG_ROOT "" CACHE PATH "libjpeg SDK root (include/, lib/, bin/, doc/)")
  find_package(JPEG REQUIRED)
  if(WIN32)
    find_file(JPEG_LICENSE_FILE NAMES LICENSE.md
      HINTS "${JPEG_ROOT}/doc" "${JPEG_ROOT}" REQUIRED NO_DEFAULT_PATH)
    find_file(JPEG_IJG_NOTICE_FILE NAMES README.ijg
      HINTS "${JPEG_ROOT}/doc" "${JPEG_ROOT}" REQUIRED NO_DEFAULT_PATH)
  endif()
  add_subdirectory(third_party/llama-jinja EXCLUDE_FROM_ALL)
  add_subdirectory(third_party/xgrammar EXCLUDE_FROM_ALL)
endif()

if(NINFER_BUILD_PRODUCT_SUPPORT)
  add_library(ninfer::toml INTERFACE IMPORTED GLOBAL)
  target_include_directories(ninfer::toml INTERFACE
    ${PROJECT_SOURCE_DIR}/third_party/tomlplusplus)
  target_compile_features(ninfer::toml INTERFACE cxx_std_17)

  # Media acquisition uses CURLOPT_PROTOCOLS_STR and CURLOPT_REDIR_PROTOCOLS_STR,
  # introduced in libcurl 7.85 (not merely the version of the maintainer environment).
  if(WIN32)
    set(CURL_ROOT "P:/third_party/curl-inst" CACHE PATH "libcurl install root (include/, lib/, bin/)")
    find_path(CURL_INCLUDE_DIR NAMES curl/curl.h HINTS ${CURL_ROOT}/include NO_DEFAULT_PATH)
    find_library(CURL_LIBRARY NAMES libcurl_imp libcurl curl HINTS ${CURL_ROOT}/lib NO_DEFAULT_PATH)
    if(NOT CURL_INCLUDE_DIR OR NOT CURL_LIBRARY)
      message(FATAL_ERROR "libcurl not found under ${CURL_ROOT}; set CURL_ROOT")
    endif()
    file(STRINGS ${CURL_INCLUDE_DIR}/curl/curlver.h curl_version_line
      REGEX "^#define LIBCURL_VERSION \"[0-9.]+")
    string(REGEX MATCH "[0-9]+\\.[0-9]+(\\.[0-9]+)?" curl_version "${curl_version_line}")
    if(curl_version VERSION_LESS 7.85)
      message(FATAL_ERROR "libcurl >= 7.85 is required; ${CURL_ROOT} has ${curl_version}")
    endif()
    add_library(ninfer::libcurl INTERFACE IMPORTED GLOBAL)
    target_include_directories(ninfer::libcurl INTERFACE ${CURL_INCLUDE_DIR})
    target_link_libraries(ninfer::libcurl INTERFACE ${CURL_LIBRARY})
    message(STATUS "libcurl ${curl_version}: ${CURL_ROOT}")
  else()
    pkg_check_modules(LIBCURL REQUIRED IMPORTED_TARGET GLOBAL libcurl>=7.85)
    add_library(ninfer::libcurl ALIAS PkgConfig::LIBCURL)
  endif()
  # cpp-httplib decodes gzip, deflate and zstd request bodies (TypeSafe's SDKs zstd-compress
  # every body from 1 KiB) and encodes responses for clients that accept gzip or zstd. Every
  # consumer sees the same definitions, so httplib's inline code is identical in each
  # translation unit.
  if(WIN32)
    # A DLL keeps its own copy private, so the vendored static libraries add no runtime library
    # and meet no other zlib or zstd in the process.
    add_subdirectory(third_party/zlib EXCLUDE_FROM_ALL)
    add_subdirectory(third_party/zstd EXCLUDE_FROM_ALL)
    set(ninfer_http_codecs ninfer_zlib ninfer_zstd)
  else()
    # The distribution's libcurl and FFmpeg normally link the system zlib, and libcurl libzstd.
    # A second static copy in the executable would interpose on theirs through ELF symbol
    # resolution, so Linux links the system libraries.
    pkg_check_modules(NINFER_ZLIB REQUIRED IMPORTED_TARGET GLOBAL zlib)
    pkg_check_modules(NINFER_ZSTD REQUIRED IMPORTED_TARGET GLOBAL libzstd>=1.4)
    set(ninfer_http_codecs PkgConfig::NINFER_ZLIB PkgConfig::NINFER_ZSTD)
  endif()
  add_library(ninfer::httplib INTERFACE IMPORTED GLOBAL)
  target_include_directories(ninfer::httplib INTERFACE
    ${PROJECT_SOURCE_DIR}/third_party/cpp-httplib)
  target_compile_definitions(ninfer::httplib INTERFACE
    CPPHTTPLIB_ZLIB_SUPPORT CPPHTTPLIB_ZSTD_SUPPORT)
  target_link_libraries(ninfer::httplib INTERFACE ${ninfer_http_codecs})
  add_subdirectory(third_party/spdlog)
endif()

# Windows has no rpath: CTest prepends the directories holding the shared libraries that
# executables load at run time to PATH.
set(NINFER_RUNTIME_DLL_DIRS "")
if(NINFER_BACKEND_CUDA)
  list(APPEND NINFER_RUNTIME_DLL_DIRS "${CUDAToolkit_BIN_DIR}" "${CUDAToolkit_BIN_DIR}/x64")
elseif(NINFER_BACKEND_SYCL AND WIN32)
  get_filename_component(ninfer_sycl_compiler_dir "${CMAKE_CXX_COMPILER}" DIRECTORY)
  if(EXISTS "${ninfer_sycl_compiler_dir}")
    list(APPEND NINFER_RUNTIME_DLL_DIRS "${ninfer_sycl_compiler_dir}")
  endif()
  if(DEFINED ENV{ONEAPI_ROOT} AND EXISTS "$ENV{ONEAPI_ROOT}/compiler/latest/bin")
    list(APPEND NINFER_RUNTIME_DLL_DIRS "$ENV{ONEAPI_ROOT}/compiler/latest/bin")
  endif()
  list(REMOVE_DUPLICATES NINFER_RUNTIME_DLL_DIRS)
endif()
if(WIN32)
  list(APPEND NINFER_RUNTIME_DLL_DIRS "${FFMPEG_ROOT}/bin" "${HWLOC_ROOT}/bin")
  if(NINFER_BUILD_ENGINE)
    list(APPEND NINFER_RUNTIME_DLL_DIRS "${JPEG_ROOT}/bin")
  endif()
  if(NINFER_BUILD_PRODUCT_SUPPORT)
    list(APPEND NINFER_RUNTIME_DLL_DIRS "${CURL_ROOT}/bin")
  endif()
endif()
