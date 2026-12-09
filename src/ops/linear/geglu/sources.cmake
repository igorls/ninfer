target_sources(ninfer_ops PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/linear_geglu.cpp"
)

if(NINFER_TARGET STREQUAL "rtx5090")
  target_sources(ninfer_ops_non_rdc PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/bf16/rtx5090/shapes/n4096_k512.cu"
  )
endif()
