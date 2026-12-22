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

# DiT 九列内核逐线程采样。仅在诊断构建中
# 启用；默认 OFF 时热路径无采样分支、无额外记录。
option(VOXCPM_DIT_THREAD_TRACE "Enable DiT per-thread trace sampling (diagnostic)" OFF)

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
    src/vae-repack.cpp
    src/prefill-matmul.cpp
    src/dit-matmul.cpp
    src/dit-matmul-q8.cpp
    src/dit-matmul-split.cpp
    src/dit-matmul-trace.cpp
    src/dit-requantize.cpp
    src/feat-encoder.cpp
    src/feat-matmul.cpp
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

# 仅为专用内核启用对应指令，运行时再检查 HWCAP。
# vae-repack.cpp 的逐块乘加与 ggml_vec_dot_q8_0_q8_0 同用 vmlaq 内建函数，浮点收缩策略
# 须与 ggml-cpu 目标一致（编译器默认），不能单独加 -ffp-contract=off：NDK clang 会把
# ggml 的 vmla 融合为 FMLA，关闭收缩会使兼容 SDOT 与 ggml 差 1 ulp。
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64)$" AND (ANDROID OR CMAKE_SYSTEM_NAME STREQUAL "Linux"))
    set_source_files_properties(src/dit-matmul-q8.cpp src/vae-repack.cpp PROPERTIES COMPILE_OPTIONS "-march=armv8.6-a+dotprod+i8mm")
    set_source_files_properties(src/dit-matmul.cpp src/prefill-matmul.cpp PROPERTIES COMPILE_OPTIONS "-march=armv8.2-a+fp16fml")
    set_source_files_properties(src/feat-matmul.cpp PROPERTIES COMPILE_OPTIONS "-march=armv8.2-a+dotprod")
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

# 与脚本、导出和 QA 共用默认候选，配置变更后自动重新生成。
# tts-bin 只对这一个产物默认开启 DiT MLP 重排，其余模型三影子全关（见 tts_cli.h）。
set(model_defaults "${CMAKE_CURRENT_SOURCE_DIR}/../config/model-defaults.env")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${model_defaults}")
file(STRINGS "${model_defaults}" cfg_deploy REGEX "^CFG_DEPLOY=")
if(NOT cfg_deploy MATCHES "^CFG_DEPLOY=([A-Za-z0-9_.-]+\\.gguf)$")
    message(FATAL_ERROR "Invalid CFG_DEPLOY in ${model_defaults}")
endif()
add_compile_definitions(VOXCPM_DEFAULT_MODEL="../models/${CMAKE_MATCH_1}")

add_executable(voxcpm-prefill-forward tools/prefill_forward.cpp)
target_link_libraries(voxcpm-prefill-forward PRIVATE voxcpm)
target_include_directories(voxcpm-prefill-forward PRIVATE ${CMAKE_SOURCE_DIR})

# 蒸馏 DiT 同输入开环诊断，仅输出逐帧统计。
add_executable(voxcpm-dit-replay tools/dit_replay.cpp)
target_link_libraries(voxcpm-dit-replay PRIVATE voxcpm)
target_include_directories(voxcpm-dit-replay PRIVATE ${CMAKE_SOURCE_DIR})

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
# 依赖外部资产（模型 GGUF、分词器、参考音色、assets/mock）的测试须显式启用，避免普通
# CTest 自动发起长耗时或设备任务；启用后缺少资产由脚本报告具体缺项。
option(VOXCPM_BUILD_INTEGRATION_TESTS "Build tests that need model/tokenizer/prompt assets and assets/mock" OFF)
if(VOXCPM_BUILD_TESTS)
    enable_testing()
    foreach(name vae-stream-kernel prefill-audio-only repack-only prefill-matmul vae-repack)
        string(REPLACE "-" "_" file "${name}")
        if(name MATCHES "^(prefill-matmul|vae-repack)$")
            set(file p0_matmul)
        endif()
        add_executable(${name}-test tests/${file}_test.cpp)
        target_link_libraries(${name}-test PRIVATE voxcpm)
        add_test(NAME ${name} COMMAND ${name}-test)
        set_tests_properties(${name} PROPERTIES LABELS graph)
    endforeach()
    target_compile_definitions(vae-repack-test PRIVATE TEST_VAE)
    # 测试分层（标签）：
    #   unit         不依赖模型与 ggml 计算，日常运行（布局、判定、分词、加载、文件格式）
    #   graph        ggml CPU 小图，日常运行（KV cache、FSQ、CFM、后端 arena、九列矩阵乘）
    #   integration  指定 GGUF、分词器、参考音色与转写，推理链路修改后运行（需显式启用）
    #   regression   同源完整 mock 与 captures：L2、L4（需显式启用）
    #   device       QCS8550 / SM6650 数值、内核与影子派生，由 scripts/guard_*.sh 在设备上执行
    # 按层运行：ctest -L '^(unit|graph)$' --no-tests=error
    add_executable(tts-cli-test tests/tts_cli_test.cpp)
    target_link_libraries(tts-cli-test PRIVATE voxcpm)
    add_test(NAME tts-cli COMMAND tts-cli-test)
    set_tests_properties(tts-cli PROPERTIES LABELS unit)
    add_executable(f16-qo-test tests/f16_qo_test.cpp)
    target_link_libraries(f16-qo-test PRIVATE voxcpm)
    add_test(NAME f16-qo COMMAND f16-qo-test)
    set_tests_properties(f16-qo PROPERTIES LABELS graph)
    add_executable(seq-qc-test tests/seq_qc_test.cpp)
    target_link_libraries(seq-qc-test PRIVATE voxcpm)
    add_test(NAME seq-qc COMMAND seq-qc-test)
    set_tests_properties(seq-qc PROPERTIES LABELS unit)
    add_executable(dit-qc-test tests/dit_qc_test.cpp)
    target_link_libraries(dit-qc-test PRIVATE voxcpm)
    add_test(NAME dit-qc COMMAND dit-qc-test)
    set_tests_properties(dit-qc PROPERTIES LABELS unit)
    add_executable(feat-matmul5-test tests/feat_matmul5_test.cpp)
    target_link_libraries(feat-matmul5-test PRIVATE voxcpm)
    add_test(NAME feat-matmul5 COMMAND feat-matmul5-test)
    set_tests_properties(feat-matmul5 PROPERTIES LABELS graph)

    add_executable(dit-matmul9-test tests/dit_matmul9_test.cpp)
    target_link_libraries(dit-matmul9-test PRIVATE voxcpm)
    add_test(NAME dit-matmul9 COMMAND dit-matmul9-test)
    set_tests_properties(dit-matmul9 PROPERTIES LABELS graph)
    add_executable(backend-test tests/backend_test.cpp)
    target_include_directories(backend-test PRIVATE ${CMAKE_SOURCE_DIR})
    target_link_libraries(backend-test PRIVATE voxcpm)
    add_test(NAME backend COMMAND backend-test)
    set_tests_properties(backend PROPERTIES LABELS graph)
    # 行分配纯函数与状态机的确定性测试，不依赖 ggml，主机和端侧都运行。
    add_executable(dit-row-split-test tests/dit_row_split_test.cpp src/dit-matmul-split.cpp)
    target_include_directories(dit-row-split-test PRIVATE ${CMAKE_SOURCE_DIR})
    add_test(NAME dit-row-split COMMAND dit-row-split-test)
    set_tests_properties(dit-row-split PROPERTIES LABELS unit)
    if(NOT CMAKE_CROSSCOMPILING AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
        add_test(NAME qc-env COMMAND bash ${CMAKE_SOURCE_DIR}/tests/qc_env_test.sh)
        add_test(NAME qc-guard COMMAND bash ${CMAKE_SOURCE_DIR}/tests/qc_guard_test.sh)
        add_test(NAME qcs-profiles COMMAND bash ${CMAKE_SOURCE_DIR}/tests/profiles_test.sh)
        set_tests_properties(qc-env qc-guard qcs-profiles PROPERTIES LABELS unit)
    endif()
    add_executable(timestretch-test tests/timestretch_test.cpp)
    target_include_directories(timestretch-test PRIVATE ${CMAKE_SOURCE_DIR})
    target_link_libraries(timestretch-test PRIVATE voxcpm-audio)
    add_test(NAME timestretch COMMAND timestretch-test)
    set_tests_properties(timestretch PROPERTIES LABELS unit)
    add_executable(vae-pipeline-test tests/vae_pipeline_test.cpp)
    target_include_directories(vae-pipeline-test PRIVATE ${CMAKE_SOURCE_DIR})
    target_link_libraries(vae-pipeline-test PRIVATE voxcpm-audio)
    add_test(NAME vae-pipeline COMMAND vae-pipeline-test)
    set_tests_properties(vae-pipeline PROPERTIES LABELS unit TIMEOUT 30)

    # ---- 第一批：无模型布局与判定测试（生产路径与测试共用 tts/*.h 的提取实现）----
    add_executable(prompt-feat-test tests/prompt_feat_test.cpp)
    target_include_directories(prompt-feat-test PRIVATE ${CMAKE_SOURCE_DIR})
    target_link_libraries(prompt-feat-test PRIVATE voxcpm)  # voxcpm/prefill.h 的 prefill_max_len
    add_test(NAME prompt-feat COMMAND prompt-feat-test)
    set_tests_properties(prompt-feat PROPERTIES LABELS unit)
    add_executable(ar-control-test tests/ar_control_test.cpp)
    target_include_directories(ar-control-test PRIVATE ${CMAKE_SOURCE_DIR})
    add_test(NAME ar-control COMMAND ar-control-test)
    set_tests_properties(ar-control PROPERTIES LABELS unit)
    add_executable(vae-stream-layout-test tests/vae_stream_layout_test.cpp)
    target_include_directories(vae-stream-layout-test PRIVATE ${CMAKE_SOURCE_DIR})
    add_test(NAME vae-stream-layout COMMAND vae-stream-layout-test)
    set_tests_properties(vae-stream-layout PROPERTIES LABELS unit)

    # ---- 第二批：ggml CPU 小图测试（KV cache / FSQ / CFM），临时 GGUF 夹具，不依赖外部资产 ----
    add_executable(fsq-test tests/fsq_test.cpp)
    target_include_directories(fsq-test PRIVATE ${CMAKE_SOURCE_DIR})
    target_link_libraries(fsq-test PRIVATE voxcpm)
    add_test(NAME fsq COMMAND fsq-test)
    set_tests_properties(fsq PROPERTIES LABELS graph)
    add_executable(kv-cache-test tests/kv_cache_test.cpp)
    target_include_directories(kv-cache-test PRIVATE ${CMAKE_SOURCE_DIR})
    target_link_libraries(kv-cache-test PRIVATE voxcpm)
    add_test(NAME kv-cache COMMAND kv-cache-test)
    set_tests_properties(kv-cache PROPERTIES LABELS graph)
    add_executable(cfm-test tests/cfm_test.cpp)
    target_include_directories(cfm-test PRIVATE ${CMAKE_SOURCE_DIR})
    target_link_libraries(cfm-test PRIVATE voxcpm)
    add_test(NAME cfm COMMAND cfm-test)
    set_tests_properties(cfm PROPERTIES LABELS graph)

    # ---- 第三批：输入、加载与配置（临时小 GGUF / npz / wav 夹具，不依赖外部资产）----
    add_executable(tokenizer-test tests/tokenizer_test.cpp)
    target_include_directories(tokenizer-test PRIVATE ${CMAKE_SOURCE_DIR})
    target_link_libraries(tokenizer-test PRIVATE voxcpm)
    add_test(NAME tokenizer COMMAND tokenizer-test)
    set_tests_properties(tokenizer PROPERTIES LABELS unit)
    add_executable(model-config-test tests/model_config_test.cpp)
    target_include_directories(model-config-test PRIVATE ${CMAKE_SOURCE_DIR})
    target_link_libraries(model-config-test PRIVATE voxcpm)
    add_test(NAME model-config COMMAND model-config-test)
    set_tests_properties(model-config PROPERTIES LABELS unit)
    add_executable(weight-store-test tests/weight_store_test.cpp)
    target_include_directories(weight-store-test PRIVATE ${CMAKE_SOURCE_DIR})
    target_link_libraries(weight-store-test PRIVATE voxcpm)
    add_test(NAME weight-store COMMAND weight-store-test)
    set_tests_properties(weight-store PROPERTIES LABELS unit)
    add_executable(io-utils-test tests/io_utils_test.cpp)
    target_include_directories(io-utils-test PRIVATE ${CMAKE_SOURCE_DIR})
    target_link_libraries(io-utils-test PRIVATE voxcpm)
    add_test(NAME io-utils COMMAND io-utils-test)
    set_tests_properties(io-utils PROPERTIES LABELS unit)

    add_executable(pcm-sink-test tests/pcm_sink_test.cpp tts/tts_engine.cpp)
    target_include_directories(pcm-sink-test PRIVATE ${CMAKE_SOURCE_DIR})
    target_link_libraries(pcm-sink-test PRIVATE voxcpm voxcpm-audio)
    if(VOXCPM_BUILD_INTEGRATION_TESTS)
        add_test(NAME qc-model COMMAND bash ${CMAKE_SOURCE_DIR}/tests/qc_model_test.sh)
        add_test(NAME vae-stream-equivalence COMMAND bash ${CMAKE_SOURCE_DIR}/tests/vae_stream_integration_test.sh
                 $<TARGET_FILE:vae-stream-kernel-test>)
        set_tests_properties(qc-model vae-stream-equivalence PROPERTIES LABELS integration)
        add_test(NAME pcm-sink COMMAND bash ${CMAKE_SOURCE_DIR}/tests/pcm_sink_integration_test.sh)
        set_tests_properties(pcm-sink PROPERTIES
            LABELS integration
            WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
            ENVIRONMENT "PCM_SINK_BIN=$<TARGET_FILE:pcm-sink-test>")
    endif()
    if(ANDROID)
        add_executable(android-player-test tests/android_player_test.cpp)
        target_include_directories(android-player-test PRIVATE ${CMAKE_SOURCE_DIR})
        target_link_libraries(android-player-test PRIVATE voxcpm-audio)
    endif()
endif()
