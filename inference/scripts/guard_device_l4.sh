#!/usr/bin/env bash
# autoresearch Guard（设备侧）：L4 对拍（captures 噪声钉死），验证数值安全。
# 在役环境（在役 CPU 配置）。门槛：exit 0 + frame0 mu cos ≥ 0.999 + DiT 影子派生日志。
# exit 0 = PASS。
set -euo pipefail

MODEL=${MODEL:-voxcpm1.5-0.5b-distill-unified-q4_0.gguf}
DEV_DIR=/data/local/tmp/voxcpm-mp

source "$(dirname "$0")/qc_env.sh"

adb root
adb wait-for-device
restore_governor() {
  adb shell 'for c in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do echo walt > $c; done'
}
trap restore_governor EXIT
adb shell 'for c in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do echo performance > $c; done' >/dev/null

rc=0
out=$(adb shell "cd $DEV_DIR && LD_LIBRARY_PATH=lib $QC_ENV \
  OMP_NUM_THREADS=3 taskset e0 ./bin/tts-bin --backend cpu --model model/$MODEL --tokenizer model/voxcpm-tokenizer.gguf \
  --prompt-feat mock/prefill.npz --manifest mock/manifest.json \
  --x0-dir mock/captures --out out/l4.wav --threads 3 --timesteps 10 2>&1") || rc=$?

printf '%s\n' "$out" | grep -E "LocDiT|ResLM\]|FeatEnc\]|BaseLM\]|vae\]|m5|slice|帧数|RTF 维度" || true
[ "$rc" -eq 0 ] || { echo "GUARD FAIL: tts-bin exit=$rc"; exit 1; }
grep -qF '[slice] prefix_cond ==' <<<"$out" || { echo "GUARD FAIL: cond0 未校验"; exit 1; }
grep -qE '\[tts\].*stop=1' <<<"$out" || { echo "GUARD FAIL: 未正常 stop"; exit 1; }
mu=$(printf '%s\n' "$out" | grep -oE 'frame0: mu cos=[0-9.]+' | grep -oE '[0-9.]+$' | head -1) || true
lat=$(printf '%s\n' "$out" | grep -oE 'latent cos=[0-9.]+' | head -1 | grep -oE '[0-9.]+$') || true
frames=$(printf '%s\n' "$out" | grep -oE '帧数=[0-9]+' | head -1 | grep -oE '[0-9]+') || true
echo "GUARD(device L4): model=$MODEL mu cos=$mu latent cos=$lat frames=$frames qc=[$QC_ENV]"

awk -v m="${mu:-0}" 'BEGIN { exit !(m >= 0.999) }' || { echo "GUARD FAIL: mu cos ${mu:-none} < 0.999"; exit 1; }
[ "${frames:-0}" -ge 100 ] || { echo "GUARD FAIL: frames=$frames"; exit 1; }
# 蒸馏 DiT 与官方参考不同源，按 tts-bin 的标记仅报告 latent。显式门槛优先。
if grep -F '[m5] frame0:' <<<"$out" | grep -qF 'latent 对 base-ref 仅信息级'; then
  LATENT_BAR=${LATENT_BAR:-0}
else
  LATENT_BAR=${LATENT_BAR:-0.996}
fi
if awk -v b="$LATENT_BAR" 'BEGIN { exit !(b > 0) }'; then
  awk -v l="${lat:-0}" -v b="$LATENT_BAR" 'BEGIN { exit !(l >= b) }' || \
    { echo "GUARD FAIL: latent cos ${lat:-none} < $LATENT_BAR"; exit 1; }
fi

check_dit_shadow <<<"$out"
echo "GUARD PASS"
