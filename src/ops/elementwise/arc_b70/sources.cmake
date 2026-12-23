set(_arc_b70_elementwise_sources
  "${CMAKE_CURRENT_LIST_DIR}/add_bias.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/gelu.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/logit_softcap.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/packed_swiglu.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/residual_add.cpp"
)
target_sources(ninfer_ops PRIVATE ${_arc_b70_elementwise_sources})
# Intel icx defaults to /fp:fast (FTZ + reciprocal/reassociation); require IEEE precise FP
# so subnormals, NaNs, and BF16 rounding boundaries match the public mathematical contracts.
if(MSVC OR CMAKE_CXX_SIMULATE_ID STREQUAL "MSVC")
  set_source_files_properties(${_arc_b70_elementwise_sources} PROPERTIES COMPILE_OPTIONS "/fp:precise")
else()
  set_source_files_properties(${_arc_b70_elementwise_sources} PROPERTIES COMPILE_OPTIONS "-fp-model=precise")
endif()
