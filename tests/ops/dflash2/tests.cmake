ninfer_add_op_test(ninfer_dflash2_conv_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_dflash2_conv.cpp"
  LIBRARIES ninfer_ops)

ninfer_add_op_test(ninfer_dflash2_attention_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_dflash2_attention.cpp"
  LIBRARIES ninfer_ops)

ninfer_add_op_test(ninfer_dflash2_selector_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_dflash2_selector.cpp"
  LIBRARIES ninfer_ops)

ninfer_add_op_test(ninfer_dflash2_context_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_dflash2_context.cpp"
  LIBRARIES ninfer_ops)

ninfer_add_op_test(ninfer_dflash2_drafter_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_dflash2_drafter.cpp"
  LIBRARIES ninfer_qwen4_dflash2 ninfer_ops)
