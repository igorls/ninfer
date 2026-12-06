add_library(ninfer_qwen4_dflash2 STATIC
  "${CMAKE_CURRENT_LIST_DIR}/config.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/loader.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/drafter.cpp")
ninfer_internal_includes(ninfer_qwen4_dflash2)
target_link_libraries(ninfer_qwen4_dflash2 PUBLIC ninfer_artifact ninfer_ops)
