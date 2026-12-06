ninfer_add_op_test(ninfer_linear_topk_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test.cpp"
  LIBRARIES ninfer_ops)
ninfer_add_op_test(ninfer_linear_topk_fp8_k2048_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_fp8_n248320_k2048.cpp"
  LIBRARIES ninfer_ops)
