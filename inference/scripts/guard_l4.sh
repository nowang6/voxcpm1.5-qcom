#!/usr/bin/env bash
# autoresearch Guard：主机 L4 对拍（蒸馏模型 + captures，噪声钉死）。
# 门槛：exit 0（含 cond0 哨兵 <1e-6）+ frame0 mu cos ≥ 0.999 + 正常 stop 帧数。
# exit 0 = PASS。
set -euo pipefail
cd "$(dirname "$0")/.."   # inference/

# 与设备 bench 同环境（host 无 I8MM 时影子派生自动跳过，仅验证代码路径）
MODEL=${MODEL:-voxcpm1-0.5b-distill-unified-q4_0.gguf}
export VOXCPM_DIT_QC=${DIT_QC:-cpu_q4}
export VOXCPM_DIT_QC_SCOPE=${DIT_QC_SCOPE:-mlp}
export VOXCPM_PREFILL_QC=${PREFILL_QC:-cpu_q8}

rc=0
out=$(./build-host/examples/tts-bin \
  --model "../models/$MODEL" \
  --tokenizer ../models/voxcpm-tokenizer.gguf \
  --prompt-feat ../assets/mock/prefill.npz \
  --manifest ../assets/mock/manifest.json \
  --x0-dir ../assets/mock/captures \
  --backend cpu --threads 3 --timesteps 10 --out "${OUT:-/tmp/guard_l4.wav}" 2>&1) || rc=$?
printf '%s\n' "$out" | tail -20
[ "$rc" -eq 0 ] || { echo "GUARD FAIL: tts-bin exit=$rc"; exit 1; }

grep -qF '[slice] prefix_cond ==' <<<"$out" || { echo "GUARD FAIL: cond0 未校验"; exit 1; }

mu=$(printf '%s\n' "$out" | grep -oE 'frame0: mu cos=[0-9.]+' | grep -oE '[0-9.]+$' | head -1)
frames=$(printf '%s\n' "$out" | grep -oE '帧数=[0-9]+' | head -1 | grep -oE '[0-9]+')
stopped=$(printf '%s\n' "$out" | grep -oE 'stop=[0-9]+' | head -1 | grep -oE '[0-9]+$')
echo "GUARD: frame0 mu cos=$mu frames=$frames stop=$stopped"

awk -v m="$mu" 'BEGIN { exit !(m >= 0.999) }' || { echo "GUARD FAIL: mu cos $mu < 0.999"; exit 1; }
[ "${frames:-0}" -ge 100 ] || { echo "GUARD FAIL: frames=$frames < 100"; exit 1; }
[ "${stopped:-0}" -eq 1 ] || { echo "GUARD FAIL: 未正常 stop"; exit 1; }
echo "GUARD PASS"
