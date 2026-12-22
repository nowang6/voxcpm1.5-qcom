#!/usr/bin/env bash
set -euo pipefail
unset QC_ENV LATENT_BAR DIT_Q8_COPY_EXPECT
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
mapfile -t p0_keys < <(sed -n "s/^P0(\([^,]*\),.*/\1/p" "$ROOT/src/p0-options.def")
for key in {DIT,LM,PREFILL}_QC{,_SCOPE,_LAYERS} "${p0_keys[@]}"; do
    unset "$key" "VOXCPM_$key"
done
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
# 在临时目录复现脚本相对路径。单测始终走文件名回退，集成测试显式链接 GGUF。
mkdir -p "$tmp/inference/scripts/lib" "$tmp/inference/src" "$tmp/models"
cp "$ROOT"/scripts/{qc_env.sh,guard_device_l4.sh} "$tmp/inference/scripts/"
cp "$ROOT/scripts/lib/vae-options.sh" "$tmp/inference/scripts/lib/"
cp "$ROOT/src/p0-options.def" "$tmp/inference/src/"
mkdir -p "$tmp/scripts/lib" "$tmp/config"
cp "$ROOT/../scripts/lib/model-paths.sh" "$tmp/scripts/lib/"
cp "$ROOT/../config/model-defaults.env" "$tmp/config/"
cd "$tmp/inference"
source ../config/model-defaults.env
export MODEL=$CFG_Q4
export SHADOW_LOG='[LocDiT] QC 影子派生（request=cpu_q8 scope=mlp）：成功=21 跳过=0 q4_copy=0 q8_copy=21 q8_to_q4=0 f16_to_q4=0 f16_to_q8=0 buft=CPU_REPACK'
