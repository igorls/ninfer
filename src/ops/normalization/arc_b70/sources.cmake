set(_arc_b70_normalization_sources
  "${CMAKE_CURRENT_LIST_DIR}/layer_norm.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/post_rmsnorm_residual_add.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/rmsnorm.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/unweighted_rmsnorm.cpp"
)
target_sources(ninfer_ops PRIVATE ${_arc_b70_normalization_sources})
# Require IEEE precise FP so post_rmsnorm_residual_add_rmsnorm stays 0-bit exact with
# unfused rmsnorm + residual_add + rmsnorm (prevents /fp:fast reciprocal CSE / reassociation).
if(MSVC OR CMAKE_CXX_SIMULATE_ID STREQUAL "MSVC")
  set_source_files_properties(${_arc_b70_normalization_sources} PROPERTIES COMPILE_OPTIONS "/fp:precise")
else()
  set_source_files_properties(${_arc_b70_normalization_sources} PROPERTIES COMPILE_OPTIONS "-fp-model=precise")
endif()
