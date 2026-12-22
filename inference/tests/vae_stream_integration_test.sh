#!/usr/bin/env bash
set -euo pipefail
repo=$(cd "$(dirname "$0")/../.." && pwd)
model=${PCM_TEST_MODEL:-$repo/models/voxcpm1.5-0.5b-distill-unified-dit_fsq_lm10-f16-q4_0.gguf}
[[ -f $model ]] || { echo "缺少 VAE 测试模型 $model" >&2; exit 1; }
export VOXCPM_PREFILL_QC=off VOXCPM_LM_QC=off VOXCPM_DIT_QC=off
exec "$1" "$model"
