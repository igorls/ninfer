set(_arc_b70_embedding_sources
  "${CMAKE_CURRENT_LIST_DIR}/embedding.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/interpolate_add.cpp"
)
target_sources(ninfer_ops PRIVATE ${_arc_b70_embedding_sources})
if(MSVC OR CMAKE_CXX_SIMULATE_ID STREQUAL "MSVC")
  set_source_files_properties(${_arc_b70_embedding_sources} PROPERTIES COMPILE_OPTIONS "/fp:precise")
else()
  set_source_files_properties(${_arc_b70_embedding_sources} PROPERTIES COMPILE_OPTIONS "-fp-model=precise")
endif()
