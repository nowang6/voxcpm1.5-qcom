#!/usr/bin/env bash
# 设备 RTF 基准（autoresearch Verify）：固定文本/seed/timesteps/threads，N 轮取中位。
# 先用同配置通过 L4。RTF = (prefill + decoder) / 变速后时长。
# 用法: bash scripts/bench_rtf.sh [N] [TAG]   → 末行输出 RTF_MEDIAN=x.xx
set -euo pipefail

N=${1:-3}
TAG=${2:-bench}
[[ $N =~ ^[1-9][0-9]*$ ]] || { echo "轮数须为正整数" >&2; exit 1; }
export LC_ALL=C
MODEL=${MODEL:-voxcpm1-0.5b-distill-unified-q4_0.gguf}
PREFILL_QC=${PREFILL_QC:-cpu_q8}
DIT_QC=${DIT_QC:-cpu_q4}
DIT_QC_SCOPE=${DIT_QC_SCOPE:-mlp}
DIT_QC_LAYERS=${DIT_QC_LAYERS:-}
QC_EXTRA=" VOXCPM_DIT_QC_SCOPE=$DIT_QC_SCOPE"
[ -n "$DIT_QC_LAYERS" ] && QC_EXTRA="$QC_EXTRA VOXCPM_DIT_QC_LAYERS=$DIT_QC_LAYERS"
TEXT='你好，欢迎体验 VoxCPM 语音合成模型。'
DEV_DIR=/data/local/tmp/voxcpm-mp
LOG_DIR=${LOG_DIR:-$(dirname "$0")/../autoresearch/logs}
mkdir -p "$LOG_DIR"

adb root
adb wait-for-device
restore_governor() {
  adb shell 'for c in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do echo walt > $c; done'
}
trap restore_governor EXIT
adb shell 'for c in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do echo performance > $c; done' >/dev/null

vals=()
for i in $(seq 1 "$N"); do
  f="$LOG_DIR/${TAG}-run${i}.log"
  adb shell "cd $DEV_DIR && LD_LIBRARY_PATH=lib VOXCPM_DIT_QC=$DIT_QC VOXCPM_PREFILL_QC=$PREFILL_QC$QC_EXTRA OMP_NUM_THREADS=3 taskset e0 \
    ./bin/tts-bin --backend cpu --model model/$MODEL --tokenizer model/voxcpm-tokenizer.gguf \
    --prompt-feat zero_shot_prompt_feat.npz --prompt-text \"\$(cat zero_shot_prompt.txt)\" \
    --text '$TEXT' --seed 42 --out out/tts.wav --threads 3 --timesteps 10 \
    --enable-time-stretch --tempo 0.85 2>&1" > "$f"
  stats=$(awk -f "$(dirname "$0")/rtf.awk" "$f")
  adb pull "$DEV_DIR/out/tts.wav" "${f%.log}.wav" >/dev/null
  echo "run$i $stats"
  rtf=${stats##*RTF=}
  vals+=("$rtf")
done

printf '%s\n' "${vals[@]}" | sort -n > "$LOG_DIR/${TAG}-sorted.txt"
median=$(awk '{v[NR]=$1} END {printf "%.6f", (v[int((NR+1)/2)] + v[int((NR+2)/2)]) / 2}' "$LOG_DIR/${TAG}-sorted.txt")
bt=$(adb shell dumpsys battery 2>/dev/null | grep -i temperature | grep -oE '[0-9]+' | head -1)
echo "runs: ${vals[*]} | battery_temp=$(( ${bt:-0} / 10 ))C"
echo "RTF_MEDIAN=$median"
