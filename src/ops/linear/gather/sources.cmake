target_sources(ninfer_ops PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/gather.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/bf16.cu"
  "${CMAKE_CURRENT_LIST_DIR}/fp8.cu"
  "${CMAKE_CURRENT_LIST_DIR}/keys.cu"
)
