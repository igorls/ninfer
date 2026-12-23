target_sources(ninfer_ops PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/activation_prep.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/bf16.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/dispatch.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/nvfp4_mxfp8.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/q4_g64.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/q4_g64_esimd.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/q4_g64_w4a16.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/q8_g32.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/q8_g32_esimd.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/swiglu_linear.cpp"
)
