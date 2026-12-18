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

option(VOXCPM_NATIVE "Optimize ggml for the current CPU" ON)

set(GGML_NATIVE ${VOXCPM_NATIVE} CACHE BOOL "ggml: optimize for current system" FORCE)
add_subdirectory(third_party/ggml ggml)

find_package(Threads REQUIRED)

# CLI 入口仅暴露 Q4_0 / Q8_0 两种基础类型；内部按 ggml_ftype 决策：
#   - AudioVAE 专属：fc_logvar / sr_cond embed / depthwise(7×1×C) / transpose_conv → F16
#   - 通用保留组：1D / .bias / .alpha / *_norm.weight / stop.* / locenc.special_token
#   - 强制 Q8_0：token_embd.weight、proj.*、fsq.*、locdit.in_proj/out_proj/cond_proj、
#     locdit.time_mlp.*、locdit.delta_time_mlp.*
#   - Transformer stack（blk. / residual_lm.blk. / locenc.blk. / locdit.blk.）
#     的 .attn_v.weight 与首末块 .ffn_down.weight 升精度（Q4_0/Q8_0 输入下不触发）
# 适用于 unified GGUF（含 audio_vae.decoder + dit / 后续阶段 base_lm 等）
add_executable(quantize quantize.cpp)
target_include_directories(quantize PRIVATE include)
target_link_libraries(quantize PRIVATE ggml ggml-base Threads::Threads)
