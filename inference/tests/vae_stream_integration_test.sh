#!/usr/bin/env bash
set -euo pipefail
repo=$(cd "$(dirname "$0")/../.." && pwd)
source "$repo/config/model-defaults.env"
model=${PCM_TEST_MODEL:-$repo/models/$CFG_DEPLOY}
[[ -f $model ]] || { echo "缺少 VAE 测试模型 $model" >&2; exit 1; }
export VOXCPM_PREFILL_QC=off VOXCPM_LM_QC=off VOXCPM_DIT_QC=off
exec "$1" "$model"
