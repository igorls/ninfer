set(dashboard_header "${CMAKE_CURRENT_BINARY_DIR}/dashboard_bytes.inc")
add_custom_command(OUTPUT "${dashboard_header}"
  COMMAND "${CMAKE_COMMAND}" "-DINPUT=${CMAKE_CURRENT_SOURCE_DIR}/dashboard.html"
          "-DOUTPUT=${dashboard_header}" -P "${CMAKE_CURRENT_SOURCE_DIR}/embed_dashboard.cmake"
  DEPENDS dashboard.html embed_dashboard.cmake VERBATIM)
add_executable(ninfer-supervisor WIN32
  main.cpp dashboard.cpp "${dashboard_header}" engine_child.cpp ocr_pdf.cpp sidecar_manager.cpp
  collector.cpp server.cpp frontend_server.cpp engine_proxy.cpp)
target_include_directories(ninfer-supervisor PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}
  ${CMAKE_CURRENT_BINARY_DIR} ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/include)
target_link_libraries(ninfer-supervisor PRIVATE ninfer::httplib ninfer::json ninfer_product_config)
if(TARGET CUDA::cudart)
  target_link_libraries(ninfer-supervisor PRIVATE CUDA::cudart)
endif()
if(WIN32)
  target_sources(ninfer-supervisor PRIVATE tray.cpp)
  target_link_options(ninfer-supervisor PRIVATE "LINKER:/ENTRY:mainCRTStartup")
  target_link_libraries(ninfer-supervisor PRIVATE windowsapp dxgi pdh ole32 oleaut32 uuid shell32 user32 gdi32 advapi32 ws2_32 crypt32)
  target_compile_definitions(ninfer-supervisor PRIVATE WIN32_LEAN_AND_MEAN NOMINMAX _WIN32_WINNT=0x0A00)
else()
  target_link_libraries(ninfer-supervisor PRIVATE ${CMAKE_DL_LIBS} Threads::Threads)
endif()
