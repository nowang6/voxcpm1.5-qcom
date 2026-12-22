#!/usr/bin/env bash
# VoxCPM 推理侧一条龙：编译 → 打包 → 推送 → 上板运行 → 取回音频
# 只覆盖推理侧，不含模型导出与量化（模型产物缺失时按根 README 导出和量化）。
# 纯 CPU backend。
set -euo pipefail

BASE="$(cd "$(dirname "$0")/.." && pwd)"   # inference/

# 可用 MODEL 指定其他 GGUF 文件名。
source "$BASE/../config/model-defaults.env"
MODEL=${MODEL:-$CFG_Q4}

TOK_MODEL=voxcpm-tokenizer.gguf
DEV_DIR=/data/local/tmp/voxcpm-mp

export ANDROID_NDK_HOME=${ANDROID_NDK_HOME:-$HOME/android-ndk-r27d}
NDK_LIB=$ANDROID_NDK_HOME/toolchains/llvm/prebuilt/linux-x86_64/lib/clang/18/lib/linux/aarch64

step() { echo -e "\n===== $* ====="; }

# 0. 前置检查：模型 / 音色资产已在位（导出与量化属仓库根 scripts/e2e*.sh 职责）
step "0. 前置检查"
[ -f "$BASE/../models/$MODEL" ] || { echo "缺少 models/$MODEL" >&2; exit 1; }
[ -f "$BASE/../models/$TOK_MODEL" ] || { echo "缺少 models/$TOK_MODEL" >&2; exit 1; }

for asset in out/zero_shot_prompt_feat.npz zero_shot_prompt.txt mock/manifest.json mock/prefill.npz mock/captures/frame_0000.npz; do
  [ -f "$BASE/../assets/$asset" ] || { echo "缺少 assets/$asset" >&2; exit 1; }
done

# 1. 编译：主机对拍 + Android arm64
step "1. 编译"
( cd "$BASE" \
  && cmake -S . -B build-host -DCMAKE_BUILD_TYPE=Release \
  && cmake --build build-host -j"$(nproc)" )

# 发布前先用本次构建和同一 GGUF 验证 L2（L2 工具不读取影子开关），失败时不清理设备目录。
# 注意：默认 q4_0 在现行 L2 门槛下未通过（见 quantization/README.md 的验收快照），
# 需要 L2 通过的候选时用 MODEL=voxcpm1.5-0.5b-cfg-k12_single_v1-dit_fsq_lm10.gguf。
( cd "$BASE" && \
  ./build-host/examples/voxcpm-prefill-forward --threads 3 --model "../models/$MODEL" )

# -Wno-deprecated: NDK toolchain 声明 cmake_minimum_required(VERSION 3.6)，
# CMake 4.x 在 project() 初始化阶段必报 deprecated 警告，仅能命令行压制
# （注释须放在续行链外：行续行会让 # 注释吞掉整条逻辑行）
( cd "$BASE" \
  && cmake -Wno-deprecated -B build-android \
       -DCMAKE_TOOLCHAIN_FILE="$ANDROID_NDK_HOME/build/cmake/android.toolchain.cmake" \
       -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-35 \
       -DCMAKE_BUILD_TYPE=Release \
       -DGGML_CPU_ARM_ARCH=armv8.6-a+dotprod+i8mm )

# NDK clang 偶发前端 SIGSEGV（与源码无关，崩溃复现脚本单独编译可通过），
# 增量重跑即可恢复，这里最多重试 2 次
android_built=0
for i in 1 2 3; do
  if ( cd "$BASE" && cmake --build build-android -j"$(nproc)" ); then
    android_built=1
    break
  fi
  echo "Android 编译失败（第 $i 次），重试..."
done
[ "$android_built" = 1 ] || { echo "Android 编译连续 3 次失败"; exit 1; }

# 2. 打包 + adb push（与设备布局一致，整包同步）
step "2. 打包推送"
cd "$BASE"
rm -rf voxcpm-mp
mkdir -p voxcpm-mp/{bin,lib,model,mock,out}
cp build-android/ggml/src/libggml.so \
   build-android/ggml/src/libggml-base.so \
   build-android/ggml/src/libggml-cpu.so \
   "$NDK_LIB/libomp.so" \
   voxcpm-mp/lib/
cp build-android/examples/tts-bin voxcpm-mp/bin/
cp "../models/$MODEL" "../models/$TOK_MODEL" voxcpm-mp/model/
cp -r ../assets/mock/. voxcpm-mp/mock/
cp ../assets/out/zero_shot_prompt_feat.npz ../assets/zero_shot_prompt.txt voxcpm-mp/
adb shell rm -rf "$DEV_DIR"
adb push voxcpm-mp /data/local/tmp/

step "3. L4 对拍与克隆合成"
MODEL="$MODEL" bash "$BASE/scripts/run_cpu.sh"
