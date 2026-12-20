cmake_minimum_required(VERSION 3.14)

project(inference
    VERSION 0.1.0
    DESCRIPTION "VoxCPM unified end-to-end inference with GGML (CPU)"
    LANGUAGES CXX C
)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wall -Wextra")
set(CMAKE_CXX_FLAGS_DEBUG "-g -O0")
set(CMAKE_CXX_FLAGS_RELEASE "-O3")

find_package(Threads REQUIRED)

# =============================================================================
# 诊断开关
# =============================================================================

# DiT 五列内核逐线程采样。仅在诊断构建中
# 启用；默认 OFF 时热路径无采样分支、无额外记录。
option(VOXCPM_DIT_THREAD_TRACE "Enable DiT per-thread trace sampling (diagnostic)" OFF)
# 五列内核微基准目标。开启时强制启用采样，以便读取纯内核入口/出口时间。
option(VOXCPM_BUILD_MATMUL_BENCH "Build DiT matmul microbenchmark (diagnostic)" OFF)
if(VOXCPM_BUILD_MATMUL_BENCH)
    set(VOXCPM_DIT_THREAD_TRACE ON)
endif()

# =============================================================================
# GGML (CPU backend only)
# =============================================================================

set(GGML_DIR ${CMAKE_SOURCE_DIR}/third_party/ggml)
set(GGML_CUDA OFF CACHE BOOL "ggml: use CUDA" FORCE)
set(GGML_VULKAN OFF CACHE BOOL "ggml: use Vulkan" FORCE)
# 交叉编译（Android/NDK）下 GGML_NATIVE 会探测 -mcpu=native，NDK clang 不支持，
# 强制 OFF；同时必须显式给 GGML_CPU_ARM_ARCH 注入 ISA（GGML_INTERNAL_DOTPROD/
# I8MM 等开关仅在 GGML_CPU_ALL_VARIANTS 分支生效，非 ALL_VARIANTS 下静默失效
# ——不注入则 NDK 默认 armv8-a 基线，dotprod/I8MM 全无，CPU GEMM 慢 ~2×）。
# 目标核 A720（ARMv9）完全覆盖 armv8.6-a + dotprod + i8mm 子集
if(CMAKE_CROSSCOMPILING)
    set(GGML_NATIVE OFF CACHE BOOL "ggml: optimize the build for the current system" FORCE)
    if(NOT GGML_CPU_ARM_ARCH)
        set(GGML_CPU_ARM_ARCH "armv8.6-a+dotprod+i8mm"
            CACHE STRING "ggml-cpu: -march=（覆盖 NDK 默认 armv8-a 基线）" FORCE)
    endif()
else()
    set(GGML_NATIVE ON CACHE BOOL "ggml: optimize the build for the current system" FORCE)
endif()
# vendored 子树已剪裁 examples/ tests/ 目录，显式关掉对应开关
set(GGML_BUILD_EXAMPLES OFF CACHE BOOL "ggml: build examples" FORCE)
set(GGML_BUILD_TESTS    OFF CACHE BOOL "ggml: build tests"    FORCE)

add_subdirectory(${GGML_DIR} ggml)

# =============================================================================
# VoxCPM 统一模型库（①VAE ②DiT ③BaseLM ④ResidualLM ⑤FeatEncoder ⑤'Prefill
# + tokenizer / seq-qc 影子权重 / 权重加载与后端基础设施）
# =============================================================================

add_library(voxcpm STATIC
    src/audio-vae.cpp
    src/backend.cpp
    src/base-lm.cpp
    src/context.cpp
    src/dit-matmul.cpp
    src/dit-matmul-split.cpp
    src/dit-matmul-trace.cpp
    src/dit-requantize.cpp
    src/feat-encoder.cpp
    src/prefill.cpp
    src/residual-lm.cpp
    src/seq-qc.cpp
    src/tokenizer.cpp
    src/unified-cfm.cpp
    src/weight-store.cpp
    # MiniCPM4（llama.cpp slim 迁移，见 src/models/ 各文件头注释）
    src/models/llama-graph.cpp
    src/models/llama-model.cpp
    src/models/minicpm.cpp
)

# 仅为 DiT 五列内核启用 FP16FML，运行时再检查 HWCAP。
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64)$" AND (ANDROID OR CMAKE_SYSTEM_NAME STREQUAL "Linux"))
    set_source_files_properties(src/dit-matmul.cpp PROPERTIES COMPILE_OPTIONS "-march=armv8.2-a+fp16fml")
endif()

target_include_directories(voxcpm
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}/include>
    PRIVATE
        ${CMAKE_SOURCE_DIR}/src
        ${GGML_DIR}/include
        ${GGML_DIR}/src
)

target_link_libraries(voxcpm
    PUBLIC
        ggml
        ggml-base
        Threads::Threads
)

target_compile_definitions(voxcpm
    PRIVATE
        $<$<CONFIG:Debug>:VOXCPM_DEBUG>
    PUBLIC
        # 传播到 tts-bin：未定义时头文件提供 inline 空实现，生产构建零采样开销。
        $<$<BOOL:${VOXCPM_DIT_THREAD_TRACE}>:VOXCPM_DIT_THREAD_TRACE=1>
)

# Keep the historical output path ./build/examples/
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/examples)

# =============================================================================
# voxcpm-prefill-forward: Prompt Prefill（⑤'）全序列重放 / 对拍小工具（QA L2）
# 加载 unified GGUF（含 base_lm.embed_tokens），对照 prefill.npz 十个中间量 +
# lm_init.npz 双 KV 灌装结果 + prefill→单步缝合（lm_steps.npz 第 0 帧）；
# 内置门槛表硬断言，exit code 即结论（docs/quantization-qa.md §6.1 口径）。
# QA 专用工具，隔离于 tools/；推理入口只有 tts-bin。
# =============================================================================

add_executable(voxcpm-prefill-forward tools/prefill_forward.cpp)
target_link_libraries(voxcpm-prefill-forward PRIVATE voxcpm)
target_include_directories(voxcpm-prefill-forward PRIVATE ${CMAKE_SOURCE_DIR})

# 蒸馏 DiT 同输入开环诊断，仅输出逐帧统计。
add_executable(voxcpm-dit-replay tools/dit_replay.cpp)
target_link_libraries(voxcpm-dit-replay PRIVATE voxcpm)
target_include_directories(voxcpm-dit-replay PRIVATE ${CMAKE_SOURCE_DIR})

# =============================================================================
# DiT 五列内核微基准（可选，诊断）：复用生产 dit_mul_mat 与 FMLAL custom op，
# 不维护第二份内核。构建通用 ggml 图、FMLAL 含 cast 图与单独 cast 图，输出
# 每批 P50/P95、逐线程入口/出口时间与按核吞吐。
# =============================================================================
if(VOXCPM_BUILD_MATMUL_BENCH)
    add_executable(voxcpm-dit-matmul-bench tools/dit_matmul_bench.cpp)
    target_link_libraries(voxcpm-dit-matmul-bench PRIVATE voxcpm)
    target_include_directories(voxcpm-dit-matmul-bench PRIVATE ${CMAKE_SOURCE_DIR})
endif()

# =============================================================================
# tts-bin: 端到端文本→语音整体推理（唯一推理入口，M5）：
# tokenizer → ⑤' Prefill（真实 KV 灌装）→ ③④②①⑤ AR 闭环 → ① 流式 VAE → wav
# --x0-dir 进入对拍模式（录制噪声钉死 + cond0 哨兵 + 逐帧 mu/latent cos + RTF）
# 入口为薄 main，实现见 tts/（CLI / 小工具 / TtsEngine 编排）
# =============================================================================

add_library(voxcpm-sonic STATIC third_party/sonic/sonic.c)
target_include_directories(voxcpm-sonic PUBLIC ${CMAKE_SOURCE_DIR}/third_party/sonic)
if(UNIX)
    target_link_libraries(voxcpm-sonic PUBLIC m)
endif()

add_library(voxcpm-audio STATIC tts/streaming_timestretch.cpp tts/android_pcm_player.cpp tts/vae_pipeline.cpp)
target_link_libraries(voxcpm-audio PUBLIC voxcpm-sonic Threads::Threads)
if(ANDROID)
    target_link_libraries(voxcpm-audio PRIVATE OpenSLES)
endif()

add_executable(tts-bin tts.cpp tts/tts_engine.cpp)
target_link_libraries(tts-bin PRIVATE voxcpm voxcpm-audio)
target_include_directories(tts-bin PRIVATE ${CMAKE_SOURCE_DIR})

option(VOXCPM_BUILD_TESTS "Build streaming audio regression tests" OFF)
if(VOXCPM_BUILD_TESTS)
    enable_testing()
    add_executable(tts-cli-test tests/tts_cli_test.cpp)
    target_link_libraries(tts-cli-test PRIVATE voxcpm)
    add_test(NAME tts-cli COMMAND tts-cli-test)
    add_executable(f16-qo-test tests/f16_qo_test.cpp)
    target_link_libraries(f16-qo-test PRIVATE voxcpm)
    add_test(NAME f16-qo COMMAND f16-qo-test)
    add_executable(seq-qc-test tests/seq_qc_test.cpp)
    target_link_libraries(seq-qc-test PRIVATE voxcpm)
    add_test(NAME seq-qc COMMAND seq-qc-test)
    add_executable(dit-qc-test tests/dit_qc_test.cpp)
    target_link_libraries(dit-qc-test PRIVATE voxcpm)
    add_test(NAME dit-qc COMMAND dit-qc-test)
    add_executable(dit-matmul-test tests/dit_matmul_test.cpp)
    target_link_libraries(dit-matmul-test PRIVATE voxcpm)
    add_test(NAME dit-matmul COMMAND dit-matmul-test)
    # 行分配纯函数与状态机的确定性测试，不依赖 ggml，主机和端侧都运行。
    add_executable(dit-row-split-test tests/dit_row_split_test.cpp src/dit-matmul-split.cpp)
    target_include_directories(dit-row-split-test PRIVATE ${CMAKE_SOURCE_DIR})
    add_test(NAME dit-row-split COMMAND dit-row-split-test)
    if(NOT CMAKE_CROSSCOMPILING AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
        add_test(NAME dit-split-summary COMMAND bash ${CMAKE_SOURCE_DIR}/tests/dit_split_summary_test.sh)
        add_test(NAME qc-env COMMAND bash ${CMAKE_SOURCE_DIR}/tests/qc_env_test.sh)
    endif()
    add_executable(timestretch-test tests/timestretch_test.cpp)
    target_include_directories(timestretch-test PRIVATE ${CMAKE_SOURCE_DIR})
    target_link_libraries(timestretch-test PRIVATE voxcpm-audio)
    add_test(NAME timestretch COMMAND timestretch-test)
    add_executable(vae-pipeline-test tests/vae_pipeline_test.cpp)
    target_include_directories(vae-pipeline-test PRIVATE ${CMAKE_SOURCE_DIR})
    target_link_libraries(vae-pipeline-test PRIVATE voxcpm-audio)
    add_test(NAME vae-pipeline COMMAND vae-pipeline-test)
    add_executable(pcm-sink-test tests/pcm_sink_test.cpp tts/tts_engine.cpp)
    target_include_directories(pcm-sink-test PRIVATE ${CMAKE_SOURCE_DIR})
    target_link_libraries(pcm-sink-test PRIVATE voxcpm voxcpm-audio)
    if(ANDROID)
        add_executable(android-player-test tests/android_player_test.cpp)
        target_include_directories(android-player-test PRIVATE ${CMAKE_SOURCE_DIR})
        target_link_libraries(android-player-test PRIVATE voxcpm-audio)
    endif()
endif()
