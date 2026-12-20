#!/usr/bin/env bash
# 已部署的 SM6650 上先跑 L4，再用同一配置合成。
set -euo pipefail

BASE="$(cd "$(dirname "$0")/.." && pwd)"   # inference/

# 可用 MODEL 指定其他 GGUF 文件名。
MODEL=${MODEL:-voxcpm1.5-0.5b-distill-unified-q4_0.gguf}

dit_qc=off
[[ "$MODEL" != voxcpm1-0.5b-distill-* ]] || dit_qc=cpu_q4
QC_ENV="VOXCPM_DIT_QC=$dit_qc VOXCPM_DIT_QC_SCOPE=mlp VOXCPM_PREFILL_QC=cpu_q8"
TOK_MODEL=voxcpm-tokenizer.gguf
DEV_DIR=/data/local/tmp/voxcpm-mp
TEXT=${TEXT:-'来，看这道题。有一块菜地，它的长是12米，宽是8米哦。现在要在菜地的一端留出一块最大的正方形来种土豆，剩下的地方种辣椒。那问题就是问咱们：种土豆的面积是多少？还有种辣椒的面积是多少？'}

OUT_DIR="$BASE/../assets/out"
OUT_WAV=${OUT_WAV:-tts-cpu.wav}
mkdir -p "$OUT_DIR"
adb root
adb wait-for-device
restore_governor() {
  adb shell 'for c in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do echo walt > $c; done'
}
trap restore_governor EXIT
adb shell 'for c in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do echo performance > $c; done'

run_tts() {
  adb shell "cd $DEV_DIR && LD_LIBRARY_PATH=lib OMP_NUM_THREADS=3 $QC_ENV taskset e0 \
    ./bin/tts-bin --backend cpu --threads 3 --timesteps 10 \
    --model model/$MODEL --tokenizer model/$TOK_MODEL $1"
}

run_tts '--prompt-feat mock/prefill.npz --manifest mock/manifest.json --x0-dir mock/captures --reference mock/reference.wav --out out/l4.wav' \
  2>&1 | tee "$OUT_DIR/l4.log"
awk '/\[slice\] prefix_cond ==/ { cond=1 }
     /\[tts\].*stop=1/ { stop=1 }
     /\[m5\] frame0: mu cos=/ { split($0,a,"cos="); mu=a[2]+0 }
     END { exit !(cond && stop && mu >= 0.999) }' "$OUT_DIR/l4.log" || {
  echo "L4 未通过，请检查 $OUT_DIR/l4.log" >&2
  exit 1
}

# 让设备读取文本，避免把用户输入拼进远程 shell 命令。
printf '%s' "$TEXT" | adb shell "cat > $DEV_DIR/out/text.txt"
run_tts '--prompt-feat zero_shot_prompt_feat.npz --prompt-text "$(cat zero_shot_prompt.txt)" --text "$(cat out/text.txt)" --enable-time-stretch --tempo 0.85 --seed 42 --out out/tts.wav' \
  2>&1 | tee "$OUT_DIR/${OUT_WAV%.wav}.log"
adb pull "$DEV_DIR/out/tts.wav" "$OUT_DIR/$OUT_WAV"
