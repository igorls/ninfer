target_sources(ninfer_ops PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/selection.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/decision.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/token_counts.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/candidate_selector.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/candidate_logprobs.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/target_logprobs.cpp"
)
