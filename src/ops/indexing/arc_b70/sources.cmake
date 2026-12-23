target_sources(ninfer_ops PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/batch_columns.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/features.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/gather.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/indexing.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/state_fields.cpp"
)
