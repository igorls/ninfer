add_library(ninfer_serve STATIC
  http_transport.cpp
  request_validation.cpp
  openai_chat_request.cpp
  openai_chat_response.cpp
  openai_chat_http.cpp
  openai_common.cpp
  openai_responses_request.cpp
  openai_responses_state.cpp
  openai_responses_response.cpp
  anthropic_messages_request.cpp
  anthropic_messages_response.cpp
  anthropic_messages_http.cpp
  openai_responses_store.cpp
  translate.cpp
  embedding_service.cpp
  openai_embeddings.cpp
  ollama_embed.cpp
  generation_service.cpp
  expert_route_recorder.cpp
  request_events.cpp
  operational_log.cpp
  request_log.cpp
  request_log_file.cpp
  observations.cpp
  monitor.cpp
  metrics.cpp
  http_server.cpp
  kb_cartridge.cpp
  llamacpp_props.cpp
  ninfer_hidden_states_http.cpp
  ninfer_overlays_http.cpp
  ninfer_score_http.cpp
  typesafe_systemone.cpp
  typesafe_systemone_http.cpp
  ninfer_rerank.cpp
  ninfer_rerank_http.cpp
  openai_responses_http.cpp
)
ninfer_internal_includes(ninfer_serve)
target_link_libraries(ninfer_serve
  PUBLIC ninfer_engine Threads::Threads ninfer::json ninfer::httplib ninfer_product_config
  PRIVATE ninfer_media_acquire ninfer_media_decode ninfer_product_logging ninfer_grammar)
if(NINFER_BACKEND_CUDA)
  target_link_libraries(ninfer_serve PRIVATE CUDA::cudart)
endif()
