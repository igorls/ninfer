target_sources(ninfer_ops PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/conv/conv.cu"
  "${CMAKE_CURRENT_LIST_DIR}/attention/attention.cu"
  "${CMAKE_CURRENT_LIST_DIR}/selector/selector.cu"
  "${CMAKE_CURRENT_LIST_DIR}/context/context.cu")
