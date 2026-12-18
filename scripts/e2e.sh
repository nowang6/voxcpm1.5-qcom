#!/usr/bin/env bash
# VoxCPM 端到端一条龙：清理产物 → 模型导出 → 量化 → 编译 → 上板运行 → 取回音频
# 纯 CPU backend。
# 默认 CFG 蒸馏模型链路（DISTILL=1）；DISTILL=0 回退 base 模型。
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

# DISTILL=1（默认）：CFG 蒸馏链路（dit.* 取 /data/models/voxcpm1-0.5b-distill，
# LM 栈仍官方 checkpoint）；DISTILL=0 回退 base 模型链路
DISTILL=${DISTILL:-1}
TOK_MODEL=voxcpm-tokenizer.gguf
if [ "$DISTILL" = 1 ]; then
  FP16_MODEL=${FP16_MODEL:-voxcpm1-0.5b-distill-unified-fp16.gguf}
  Q4_MODEL=${Q4_MODEL:-voxcpm1-0.5b-distill-unified-q4_0.gguf}
else
  FP16_MODEL=${FP16_MODEL:-voxcpm-0.5b-unified-fp16.gguf}
  Q4_MODEL=${Q4_MODEL:-voxcpm-0.5b-unified-q4_0.gguf}
fi
TEXT=${TEXT:-'来，看这道题。有一块菜地，它的长是12米，宽是8米哦。现在要在菜地的一端留出一块最大的正方形来种土豆，剩下的地方种辣椒。那问题就是问咱们：种土豆的面积是多少？还有种辣椒的面积是多少？'}
OUT_WAV=${OUT_WAV:-tts-cpu.wav}

export ANDROID_NDK_HOME=${ANDROID_NDK_HOME:-$HOME/android-ndk-r27d}

step() { echo -e "\n===== $* ====="; }

# 0. 清理产物（脚本会全量重建）
step "0. 清理产物"
rm -f "models/$FP16_MODEL" "models/$Q4_MODEL" "models/$TOK_MODEL"
rm -rf inference/voxcpm-mp

# 1. 模型导出（model-export/）
step "1. 模型导出$([ "$DISTILL" = 1 ] && echo '（CFG 蒸馏）')"
cd model-export
source .venv/bin/activate
if [ "$DISTILL" = 1 ]; then
  # 蒸馏：dit.*（55 张量，含 cfg_mlp）取蒸馏 safetensors，LM 栈/VAE 仍官方 checkpoint
  # → assets/weights-distill/unified.safetensors（503）→ 蒸馏 fp16 GGUF（472）
  python -m tools.export_weights --dit-weights
  python -m tools.verify_distill
  python -m tools.export_gguf --weights-dir "$ROOT/assets/weights-distill"
else
  python -m tools.export_weights
  # mock 是一次性资产，已录制则跳过
  [ -f ../assets/mock/manifest.json ] || python -m tools.record_mock
  python -m tools.verify
  python -m tools.export_gguf
fi
python -m tools.export_tokenizer_gguf
cd "$ROOT"

# 2. 量化 FP16 → Q4_0（quantization/）
step "2. 量化"
( cd quantization \
  && cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_OPENMP=OFF \
  && cmake --build build --target quantize -j"$(nproc)" \
  && ./build/quantize \
       --input "../models/$FP16_MODEL" \
       --output "../models/$Q4_MODEL" \
       --threads 8 )

# 3. 与推理侧共用构建、部署、L4 和合成参数。
MODEL="$Q4_MODEL" TEXT="$TEXT" OUT_WAV="$OUT_WAV" bash inference/scripts/e2e.sh
