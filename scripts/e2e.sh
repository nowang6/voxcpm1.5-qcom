#!/usr/bin/env bash
# VoxCPM 端到端一条龙：模型导出 → 量化 → 编译 → 上板运行 → 取回音频
# 纯 CPU backend。
# 默认 CFG 蒸馏模型链路（DISTILL=1）；DISTILL=0 回退 base 模型。
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
source config/model-defaults.env

# DISTILL=1（默认）：CFG 蒸馏链路（dit.* 取 /data/models/voxcpm1.5-0.5b-distill，
# LM 栈仍官方 checkpoint）；DISTILL=0 回退 base 模型链路
DISTILL=${DISTILL:-1}
[[ "$DISTILL" == 0 || "$DISTILL" == 1 ]] || { echo "DISTILL 仅支持 0 或 1" >&2; exit 2; }
if [ "$DISTILL" = 1 ]; then
  BUILDER=${BUILDER:-$CFG_DEPLOY_BUILDER}
  case "$BUILDER" in
    gptq149_a12_pfull)
      FP16_MODEL=${FP16_MODEL:-$QAT_FULL_FP16}
      Q4_MODEL=${Q4_MODEL:-$CFG_DEPLOY} ;;
    gptq149_a12) Q4_MODEL=${Q4_MODEL:-$CFG_A12} ;;
    lm10) Q4_MODEL=${Q4_MODEL:-${CFG_FP16%fp16.gguf}dit_fsq_lm10.gguf} ;;
    quantize) Q4_MODEL=${Q4_MODEL:-$CFG_Q4} ;;
    *) echo "未知构建方式 $BUILDER" >&2; exit 2 ;;
  esac
  FP16_MODEL=${FP16_MODEL:-$CFG_FP16}
else
  FP16_MODEL=${FP16_MODEL:-$OFFICIAL_FP16}
  Q4_MODEL=${Q4_MODEL:-$OFFICIAL_Q4}
  BUILDER=${BUILDER:-quantize}
  [[ $BUILDER == quantize ]] || { echo "官方模型仅支持 BUILDER=quantize" >&2; exit 2; }
fi
if [[ $Q4_MODEL == "$CFG_DEPLOY" && $BUILDER != "$CFG_DEPLOY_BUILDER" ]] ||
   [[ $Q4_MODEL == "$CFG_A12" && $BUILDER != gptq149_a12 ]] ||
   [[ $FP16_MODEL == "$CFG_FP16" && $BUILDER == gptq149_a12_pfull ]] ||
   [[ $FP16_MODEL == "$QAT_FULL_FP16" && $BUILDER != gptq149_a12_pfull ]] ||
   [[ $Q4_MODEL == "$CFG_Q4" && $BUILDER != quantize ]]; then
  echo "保留文件名 $Q4_MODEL 与 BUILDER=$BUILDER 不符，请指定独立输出名" >&2
  exit 2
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
# GPTQ 构建按钉住的 FP16 摘要校验输入，已有同源 FP16 时直接复用（与第 2 步缓存同一约定，
# 需重导出时删除 models/$FP16_MODEL）。lm10/quantize 没有摘要守卫，始终重新导出。
case "$BUILDER" in gptq149_a12|gptq149_a12_pfull) reuse_fp16=1 ;; *) reuse_fp16=0 ;; esac
if [[ $reuse_fp16 == 1 && -f "$ROOT/models/$FP16_MODEL" ]]; then
  echo "复用已有 models/$FP16_MODEL，跳过导出与对拍"
  ln "$ROOT/models/$FP16_MODEL" "$stage/$FP16_MODEL"
elif [[ $BUILDER == gptq149_a12_pfull ]]; then
  ckpt="$ROOT/dit-qat-distill/runs/P-full/final/model.safetensors"
  weights="$ROOT/assets/weights/cfg-qat/P-full"
  python -m tools.export_weights --dit-weights "$ckpt" --output "$weights/unified.safetensors"
  python -m tools.verify_distill --dit-weights "$ckpt" --weights-dir "$weights"
  python -m tools.export_gguf --weights-dir "$weights" --model-name VoxCPM1.5-0.5B-Distill-QAT-P-full-fp16 --output "$stage/$FP16_MODEL"
elif [ "$DISTILL" = 1 ]; then
  # 蒸馏：dit.*（91 张量，含 cfg_mlp）取蒸馏 safetensors，LM 栈/VAE 仍官方 checkpoint
  # → assets/weights/cfg/k12_single_v1/unified.safetensors（621）→ 蒸馏 fp16 GGUF（583）
  python -m tools.export_weights
  python -m tools.verify_distill
  python -m tools.export_gguf --output "$stage/$FP16_MODEL" --weights-dir "$ROOT/assets/weights/cfg/k12_single_v1"
else
  python -m tools.export_weights --official
  # mock 是一次性资产，已录制则跳过
  [ -f ../assets/mock/manifest.json ] || python -m tools.record_mock
  python -m tools.verify
  python -m tools.export_gguf --output "$stage/$FP16_MODEL"
fi
python -m tools.export_tokenizer_gguf --verify --output "$stage/voxcpm-tokenizer.gguf"
cd "$ROOT"

# 2. 按显式构建方式量化，所有路径共用后续验收。
step "2. 量化"
cmake -S quantization -B quantization/build -DCMAKE_BUILD_TYPE=Release -DGGML_OPENMP=OFF
cmake --build quantization/build --target quantize -j"$(nproc)"
io=(--input "$stage/$FP16_MODEL" --output "$stage/$Q4_MODEL")
case "$BUILDER" in
  gptq149_a12|gptq149_a12_pfull)
    cache=$CFG_DEPLOY
    if [[ $BUILDER == gptq149_a12 ]]; then cache=$CFG_A12; fi
    opts=(--device "${GPTQ_DEVICE:-auto}" --cache "$ROOT/models/$cache")
    if [[ -n ${GPTQ_MANIFEST:-} ]]; then opts+=(--manifest "$GPTQ_MANIFEST"); fi
    if [[ -n ${GPTQ_AUDIOVAE:-} ]]; then opts+=(--audiovae "$GPTQ_AUDIOVAE"); fi
    python "quantization/build_$BUILDER.py" "${io[@]}" "${opts[@]}"
    ;;
  lm10)
    quantization/build/quantize "${io[@]}" --threads 8 \
      --keep-f16 dit,fsq,base-3,base-7,base-9,base-13,base-16,base-18,base-19,base-20,base-21,base-23
    ;;
  quantize) quantization/build/quantize "${io[@]}" --threads 8 ;;
esac

step "3. 主机 L0/L1 验收"
FP16_GGUF="$stage/$FP16_MODEL" SKIP_L2=1 bash quantization/run_qa.sh "$stage/$Q4_MODEL"
for artifact in "$stage"/*; do
  # 命中缓存时两者为同一 inode，mv 会报错。
  [[ $artifact -ef "$ROOT/models/${artifact##*/}" ]] || mv -- "$artifact" "$ROOT/models/"
done

# 4. 与推理侧共用构建、部署、L4 和合成参数。
MODEL="$Q4_MODEL" TEXT="$TEXT" OUT_WAV="$OUT_WAV" bash inference/scripts/e2e.sh
