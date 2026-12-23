# Definitions and immutable weights are independent of execution ownership.
add_library(ninfer_model_loading STATIC
  registry.cpp
  common/frontend/resources.cpp
  common/frontend/digest.cpp
  common/bindings.cpp
  common/dflash/config.cpp
  common/dflash/weights.cpp
  common/parallel.cpp
  common/parallel_weights.cpp
  common/vision/resources.cpp
  common/weights.cpp)
if(NINFER_ENABLE_QWEN3_5 OR NINFER_ENABLE_QWEN4_EXP OR NINFER_ENABLE_INKLING2)
  target_sources(ninfer_model_loading PRIVATE common/moe/weights.cpp)
endif()
if(NINFER_ENABLE_QWEN4_EXP)
  target_sources(ninfer_model_loading PRIVATE
    qwen4_exp/ple/parameters.cpp
    qwen4_exp/ple/disk/table.cpp
    qwen4_exp/ple/host/table.cpp)
endif()
if(NINFER_ENABLE_GEMMA_EMBEDDING2)
  target_sources(ninfer_model_loading PRIVATE
    gemma_embedding2/config.cpp
    gemma_embedding2/definition.cpp
    gemma_embedding2/load.cpp
    gemma_embedding2/model.cpp)
endif()
ninfer_internal_includes(ninfer_model_loading)
target_link_libraries(ninfer_model_loading PUBLIC ninfer_artifact ninfer_text ninfer_ops ninfer_deployment)
target_compile_definitions(ninfer_model_loading PUBLIC
  NINFER_ENABLE_INKLING2=$<BOOL:${NINFER_ENABLE_INKLING2}>
  NINFER_ENABLE_QWEN3_5=$<BOOL:${NINFER_ENABLE_QWEN3_5}>
  NINFER_ENABLE_QWEN4_EXP=$<BOOL:${NINFER_ENABLE_QWEN4_EXP}>
  NINFER_ENABLE_GEMMA_EMBEDDING2=$<BOOL:${NINFER_ENABLE_GEMMA_EMBEDDING2}>)
if(NINFER_ENABLE_INKLING2)
  target_sources(ninfer_model_loading PRIVATE
    inkling2/frontend/resources.cpp
    inkling2/frontend/processor_config.cpp)
endif()

# Coordinator-owned sessions, context directories and frontend policy.
add_library(ninfer_model_control STATIC
  common/batch.cpp
  common/token_input.cpp
  common/frontend/chat_template.cpp
  common/frontend/prompt.cpp
  common/frontend/output_resources.cpp
  common/frontend/output_session.cpp
  common/frontend/reasoning_loop_guard.cpp
  common/frontend/tools.cpp
  common/frontend/image_transform.cpp
  common/frontend/media_cache.cpp
  common/vision/window.cpp
  common/context/directory.cpp
  common/context/directory/records.cpp
  common/context/directory/state.cpp
  common/context/directory/pages.cpp
  common/context/directory/history.cpp
  common/context/prefix.cpp
  common/context/request_ledger.cpp
  common/context/work.cpp
  common/speculative/calibration.cpp
  common/speculative/controller.cpp
  common/speculative/cost_model.cpp
  common/speculative/growth.cpp
  common/speculative/lookup.cpp
  common/speculative/round_plan.cpp)
if(NINFER_ENABLE_GEMMA_EMBEDDING2)
  target_sources(ninfer_model_control PRIVATE
    gemma_embedding2/audio_preprocess.cpp
    gemma_embedding2/frontend.cpp
    gemma_embedding2/vision_preprocess.cpp)
endif()
if(NINFER_ENABLE_INKLING2)
  target_sources(ninfer_model_control PRIVATE
    inkling2/frontend/chat_template.cpp
    inkling2/frontend/prompt_layout.cpp
    inkling2/frontend/frontend.cpp
    inkling2/frontend/output.cpp
    inkling2/frontend/tool_contract.cpp
    inkling2/frontend/block_decoder.cpp
    inkling2/frontend/tool_grammar.cpp
    inkling2/frontend/processor.cpp
    inkling2/prefix_identity.cpp)
endif()
ninfer_internal_includes(ninfer_model_control)
target_link_libraries(ninfer_model_control
  PUBLIC ninfer_model_loading ninfer_runtime_support
  PRIVATE ninfer_media_decode ninfer_jinja ninfer_grammar ninfer_xgrammar)
target_include_directories(ninfer_model_control PRIVATE
  ${PROJECT_SOURCE_DIR}/third_party/xgrammar/cpp)
target_include_directories(ninfer_model_control SYSTEM PRIVATE
  ${PROJECT_SOURCE_DIR}/third_party/xgrammar/3rdparty/picojson)

if(NINFER_ENABLE_DISTRIBUTED)
  target_sources(ninfer_model_control PRIVATE common/context/wire.cpp common/vision/input.cpp
    common/parallel_wire.cpp)
  target_link_libraries(ninfer_model_control PRIVATE ninfer_distributed_wire)
endif()

# Rank-owned storage, mathematical execution and graph preparation.
add_library(ninfer_model_execution STATIC
  common/graph.cpp
  common/graph/patch_site.cpp
  common/graph/target_body.cpp
  common/graph/suite.cpp
  common/graph_preparation.cpp
  common/vocabulary.cpp
  common/vision/execution.cpp
  common/parallel_execution.cpp
  common/context/storage.cpp
  common/context/transfer.cpp
  common/moe/schedule.cpp)
if(NINFER_ENABLE_QWEN3_5 OR NINFER_ENABLE_QWEN4_EXP)
  target_sources(ninfer_model_execution PRIVATE common/moe/execution.cpp)
endif()
if(NINFER_ENABLE_QWEN4_EXP)
  target_sources(ninfer_model_execution PRIVATE
    qwen4_exp/ple/hash.cpp
    qwen4_exp/ple/upload.cpp
    qwen4_exp/ple/disk/row_reader.cpp
    qwen4_exp/ple/disk/prepare.cpp
    qwen4_exp/ple/host/row_decoder.cpp)
endif()
if(NINFER_ENABLE_GEMMA_EMBEDDING2)
  target_sources(ninfer_model_execution PRIVATE gemma_embedding2/program.cpp)
endif()
ninfer_internal_includes(ninfer_model_execution)
target_link_libraries(ninfer_model_execution
  PUBLIC ninfer_model_loading ninfer_model_control ninfer_ops ninfer_runtime_support)

if(NINFER_TARGET STREQUAL "rtx5090")
  target_link_libraries(ninfer_model_execution PRIVATE ninfer_cpu_executor)
  target_sources(ninfer_model_execution PRIVATE
    common/moe/offload/plan.cpp
    common/moe/offload/resources.cpp
    common/moe/offload/execution.cpp
    common/moe/offload/graph.cpp
    common/moe/offload/schedule.cpp)
endif()

include(common/qwen/sources.cmake)
if(NINFER_ENABLE_QWEN4_EXP)
  include(qwen4_exp/loading_sources.cmake)
  include(qwen4_exp/execution_sources.cmake)
  include(qwen4_exp/session_sources.cmake)
endif()
if(NINFER_ENABLE_QWEN3_5)
  include(qwen3_5/loading_sources.cmake)
  include(qwen3_5/execution_sources.cmake)
  include(qwen3_5/program_sources.cmake)
  include(qwen3_5/session_sources.cmake)
endif()
if(NINFER_ENABLE_INKLING2)
  include(inkling2/loading_sources.cmake)
  include(inkling2/execution_sources.cmake)
  include(inkling2/session_sources.cmake)
endif()
include(muse_glimmer/loading_sources.cmake)
include(muse_glimmer/execution_sources.cmake)
include(muse_glimmer/session_sources.cmake)
