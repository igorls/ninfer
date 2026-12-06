target_sources(ninfer_ops_non_rdc PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/launch.cu"
  "${CMAKE_CURRENT_LIST_DIR}/h2048_engine.cu"
  "${CMAKE_CURRENT_LIST_DIR}/h2048_tma.cu")
