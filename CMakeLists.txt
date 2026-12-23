cmake_minimum_required(VERSION 3.24)
project(glimmer LANGUAGES CXX CUDA ASM)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_ARCHITECTURES 89-real)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build configuration" FORCE)
endif()

find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)
find_package(PkgConfig REQUIRED)
pkg_check_modules(PCRE REQUIRED IMPORTED_TARGET libpcre2-8)
pkg_check_modules(LLHTTP REQUIRED IMPORTED_TARGET libllhttp)
pkg_check_modules(FFMPEG REQUIRED IMPORTED_TARGET libavcodec libavformat libavutil libswscale)

add_library(core STATIC
  engine/attention.cu
  engine/batch.cpp
  engine/dense.cu
  engine/draft.cu
  engine/draft_weights.cpp
  engine/gguf.cpp
  engine/pages.cpp
  engine/residual.cu
  engine/selection.cu
  engine/runtime.cpp
  engine/tree.cpp
  engine/vision.cu
  engine/vision_weights.cpp
  engine/weights.cpp
  serve/chat.cpp
  serve/generation.cpp
  serve/media.cpp
  serve/repetition.cpp
  serve/tokenizer.cpp)
target_include_directories(core PUBLIC engine serve)
target_compile_options(core PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-march=native;-Wall;-Wextra;-Wno-missing-field-initializers>
  $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo;--expt-relaxed-constexpr>)
target_link_libraries(core PUBLIC CUDA::cudart CUDA::cuda_driver Threads::Threads PkgConfig::PCRE PkgConfig::FFMPEG)

# Keep the web client entirely inside the executable so the working directory
# cannot affect which files the loopback server exposes.
set(BUNDLE "${CMAKE_CURRENT_BINARY_DIR}/web_assets.cpp")
set(ASSEMBLY "${CMAKE_CURRENT_BINARY_DIR}/web_assets.S")
file(GLOB_RECURSE WEB_FILES CONFIGURE_DEPENDS LIST_DIRECTORIES false "${CMAKE_CURRENT_SOURCE_DIR}/web/*")
add_custom_command(OUTPUT "${BUNDLE}" "${ASSEMBLY}"
  COMMAND ${CMAKE_COMMAND} "-DROOT=${CMAKE_CURRENT_SOURCE_DIR}/web" "-DOUT=${BUNDLE}" "-DASM=${ASSEMBLY}"
          -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed.cmake"
  DEPENDS cmake/embed.cmake ${WEB_FILES} VERBATIM)
add_executable(glimmer
  serve/main.cpp
  serve/server.cpp
  serve/pool.cpp
  serve/responses.cpp
  serve/http.cpp
  serve/telemetry.cpp
  "${BUNDLE}" "${ASSEMBLY}")
target_link_libraries(glimmer PRIVATE core PkgConfig::LLHTTP CUDA::nvml)
target_compile_options(glimmer PRIVATE -Wall -Wextra)
pkg_check_modules(EDIT QUIET IMPORTED_TARGET libedit)
if(EDIT_FOUND)
  target_link_libraries(glimmer PRIVATE PkgConfig::EDIT)
  target_compile_definitions(glimmer PRIVATE GLIMMER_USE_EDITLINE)
endif()
install(TARGETS glimmer RUNTIME DESTINATION bin)

include(CTest)
if(BUILD_TESTING)
  function(glimmer_test name target source)
    add_executable(${target} tests/${source}.cpp)
    target_link_libraries(${target} PRIVATE core)
    add_test(NAME ${name} COMMAND ${target})
  endfunction()
  glimmer_test(checkpoint glimmer-check check)
  glimmer_test(gguf glimmer-gguf gguf)
  glimmer_test(tokenizer glimmer-tokenizer tokenizer)
  glimmer_test(chat glimmer-chat-test chat)
  glimmer_test(sampling glimmer-sampling sampling)
  glimmer_test(gpu glimmer-gpu gpu)
  glimmer_test(pages glimmer-pages pages)
  glimmer_test(batching glimmer-batching batching)
  glimmer_test(vision glimmer-vision vision)
  glimmer_test(kernels glimmer-kernels kernels)
  glimmer_test(sparse glimmer-sparse sparse)
  set_tests_properties(gpu pages batching vision kernels sparse PROPERTIES LABELS GPU RESOURCE_LOCK cuda)
  foreach(tool teacher draft precision)
    add_executable(glimmer-${tool} tests/${tool}.cpp)
    target_link_libraries(glimmer-${tool} PRIVATE core)
  endforeach()
endif()

add_executable(glimmer-attn-bench EXCLUDE_FROM_ALL tools/bench_attention.cpp)
target_link_libraries(glimmer-attn-bench PRIVATE core)
add_executable(glimmer-dense-bench EXCLUDE_FROM_ALL tools/bench_dense.cpp)
target_link_libraries(glimmer-dense-bench PRIVATE core)
add_executable(glimmer-context-bench EXCLUDE_FROM_ALL tools/bench_context.cpp)
target_link_libraries(glimmer-context-bench PRIVATE core)
add_executable(glimmer-vision-bench EXCLUDE_FROM_ALL tools/bench_vision.cpp)
target_link_libraries(glimmer-vision-bench PRIVATE core)
