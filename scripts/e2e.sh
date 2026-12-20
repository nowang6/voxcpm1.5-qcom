#!/usr/bin/env bash
# VoxCPM 端到端一条龙：模型导出 → 量化 → 编译 → 上板运行 → 取回音频
# 纯 CPU backend。
# 默认 CFG 蒸馏模型链路（DISTILL=1）；DISTILL=0 回退 base 模型。
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

# DISTILL=1（默认）：CFG 蒸馏链路（dit.* 取 /data/models/voxcpm1.5-0.5b-distill，
# LM 栈仍官方 checkpoint）；DISTILL=0 回退 base 模型链路
DISTILL=${DISTILL:-1}
[[ "$DISTILL" == 0 || "$DISTILL" == 1 ]] || { echo "DISTILL 仅支持 0 或 1" >&2; exit 2; }
if [ "$DISTILL" = 1 ]; then
  FP16_MODEL=${FP16_MODEL:-voxcpm1.5-0.5b-distill-unified-fp16.gguf}
  Q4_MODEL=${Q4_MODEL:-voxcpm1.5-0.5b-distill-unified-q4_0.gguf}
else
  FP16_MODEL=${FP16_MODEL:-voxcpm1.5-0.5b-unified-fp16.gguf}
  Q4_MODEL=${Q4_MODEL:-voxcpm1.5-0.5b-unified-q4_0.gguf}
fi
TEXT=${TEXT:-'来，看这道题。有一块菜地，它的长是12米，宽是8米哦。现在要在菜地的一端留出一块最大的正方形来种土豆，剩下的地方种辣椒。那问题就是问咱们：种土豆的面积是多少？还有种辣椒的面积是多少？'}
OUT_WAV=${OUT_WAV:-tts-cpu.wav}

export ANDROID_NDK_HOME=${ANDROID_NDK_HOME:-$HOME/android-ndk-r27d}

# 所有 GGUF 先写入同盘临时目录。导出、量化或 QA 失败时保留原有产物。
mkdir -p models
stage=$(mktemp -d "$ROOT/models/.e2e.XXXXXXXX")
trap 'rm -rf -- "$stage"' EXIT
for name in "$FP16_MODEL" "$Q4_MODEL"; do
  [[ "$name" == *.gguf && "$name" != */* && "$name" != voxcpm-tokenizer.gguf ]] ||
    { echo "无效模型文件名：$name" >&2; exit 2; }
done
[[ "$FP16_MODEL" != "$Q4_MODEL" ]] || { echo "两个模型文件名不能相同" >&2; exit 2; }

step() { echo -e "\n===== $* ====="; }

# 1. 模型导出（model-export/）
step "1. 模型导出$([ "$DISTILL" = 1 ] && echo '（CFG 蒸馏）')"
cd model-export
# shellcheck source=model-export/.venv/bin/activate
source .venv/bin/activate
[[ "${VIRTUAL_ENV:-}" -ef "$PWD/.venv" && "$(command -v python)" -ef "$PWD/.venv/bin/python" ]] || { echo "请检查 model-export 的 uv 环境路径" >&2; exit 1; }
if [ "$DISTILL" = 1 ]; then
  # 蒸馏：dit.*（91 张量，含 cfg_mlp）取蒸馏 safetensors，LM 栈/VAE 仍官方 checkpoint
  # → assets/weights-distill/unified.safetensors（621）→ 蒸馏 fp16 GGUF（583）
  python -m tools.export_weights --dit-weights
  python -m tools.verify_distill
  python -m tools.export_gguf --output "$stage/$FP16_MODEL" --weights-dir "$ROOT/assets/weights-distill"
else
  python -m tools.export_weights
  # mock 是一次性资产，已录制则跳过
  [ -f ../assets/mock/manifest.json ] || python -m tools.record_mock
  python -m tools.verify
  python -m tools.export_gguf --output "$stage/$FP16_MODEL"
fi
python -m tools.export_tokenizer_gguf --verify --output "$stage/voxcpm-tokenizer.gguf"
cd "$ROOT"

# 2. 量化 FP16 → Q4_0（quantization/）
step "2. 量化"
( cd quantization \
  && cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_OPENMP=OFF \
  && cmake --build build --target quantize -j"$(nproc)" \
  && ./build/quantize \
       --input "$stage/$FP16_MODEL" \
       --output "$stage/$Q4_MODEL" \
       --threads 8 )

step "3. 主机 L0/L1 验收"
FP16_GGUF="$stage/$FP16_MODEL" SKIP_L2=1 bash quantization/run_qa.sh "$stage/$Q4_MODEL"
mv -- "$stage"/* "$ROOT/models/"

# 4. 与推理侧共用构建、部署、L4 和合成参数。
MODEL="$Q4_MODEL" TEXT="$TEXT" OUT_WAV="$OUT_WAV" bash inference/scripts/e2e.sh
