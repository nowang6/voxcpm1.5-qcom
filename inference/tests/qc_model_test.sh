#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/qc_fixture.sh"
qat=voxcpm1.5-0.5b-distill-qat-P-smoke-fsq_lm10-f16-q4_0.gguf
for file in "$ROOT/../models/$MODEL" "$ROOT/../models/$qat" "$ROOT/../model-export/.venv/bin/activate"; do
  [[ -f $file ]] || { echo "缺少 QC 集成测试依赖 $file" >&2; exit 1; }
done
ln -s "$ROOT/../model-export" ../model-export
ln -s "$ROOT/scripts/qc_model.py" scripts/qc_model.py
ln -s "$ROOT/../models/$MODEL" ../models/alias.gguf
ln -s "$ROOT/../models/$qat" "../models/$qat"
(
  MODEL=alias.gguf
  source scripts/qc_env.sh
  [[ $DIT_QC == cpu_q4 && $DIT_Q8_COPY_EXPECT == 21 ]]
)
(
  MODEL=$qat
  source scripts/qc_env.sh
  [[ $QC_ENV == *DIT_QC=off*PREFILL_QC=off*LM_QC=off* ]]
)
(
  MODEL=$qat DIT_QC=cpu_q4
  source scripts/qc_env.sh
  [[ $QC_ENV == *DIT_QC=cpu_q4*PREFILL_QC=off*LM_QC=off* ]]
  check_dit_shadow <<< "$SHADOW_LOG"
)
if (export MODEL=$qat DIT_QC=cpu_q4 DIT_QC_SCOPE=all; source scripts/qc_env.sh); then exit 1; fi
if (export MODEL=$qat LM_QC=cpu_q4; source scripts/qc_env.sh); then exit 1; fi
if (export MODEL=$qat PREFILL_QC=cpu_q8; source scripts/qc_env.sh); then exit 1; fi
