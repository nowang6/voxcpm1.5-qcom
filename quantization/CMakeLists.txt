cmake_minimum_required(VERSION 3.14)
project(quantization C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# clangd / IDE: expose compile_commands.json at the source root
file(CREATE_LINK
  "${CMAKE_BINARY_DIR}/compile_commands.json"
  "${CMAKE_SOURCE_DIR}/compile_commands.json"
  SYMBOLIC
)

# 提供 BUILD_TESTING（默认 ON）；快速单元测试在 tests/，与 run_qa.sh 的 L0～L4 验收分开报告
include(CTest)

option(VOXCPM_NATIVE "Optimize ggml for the current CPU" ON)

set(GGML_NATIVE ${VOXCPM_NATIVE} CACHE BOOL "ggml: optimize for current system" FORCE)
add_subdirectory(third_party/ggml ggml)

find_package(Threads REQUIRED)

# 内部库 quantization_core：策略（quant_policy）、布局（tensor_layout）、转换内核
# （quant_kernel），供 CLI 与 CTest 共用。GGUF 读写留在 CLI。
add_library(quantization_core STATIC
  src/tensor_layout.cpp
  src/quant_policy.cpp
  src/quant_kernel.cpp
)
target_include_directories(quantization_core PUBLIC include src)
target_link_libraries(quantization_core PUBLIC ggml ggml-base Threads::Threads)

add_executable(quantize quantize.cpp)
target_link_libraries(quantize PRIVATE quantization_core)

if(BUILD_TESTING)
  add_subdirectory(tests)
endif()
