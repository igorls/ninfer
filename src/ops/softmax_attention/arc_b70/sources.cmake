target_sources(ninfer_ops PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/grouped_attention.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/packed_softmax_attention.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/vision_patch.cpp"
)
