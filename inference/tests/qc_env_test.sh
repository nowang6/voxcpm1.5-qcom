#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/qc_fixture.sh"
(
  source scripts/qc_env.sh
  [[ $DIT_QC == cpu_q4 ]]
)
(
  export DIT_QC=off PREFILL_QC=off DIT_QC_SCOPE=all
  source scripts/qc_env.sh
  [[ $QC_ENV == *'DIT_QC=off VOXCPM_DIT_QC_SCOPE=all VOXCPM_PREFILL_QC=off'* ]]
  check_dit_shadow </dev/null
)
(
  MODEL=${MODEL/-distill/}
  source scripts/qc_env.sh
  [[ $DIT_QC == off ]]
)
(
  QC_ENV='VOXCPM_DIT_QC=off VOXCPM_LM_QC=cpu_q8'
  source scripts/qc_env.sh
  [[ $DIT_QC == off && $QC_ENV == *LM_QC=cpu_q8* ]]
)
for suffix in fp16 dit_fsq_lm10-f16-q4_0; do
  (
    MODEL=${MODEL/q4_0/$suffix}
    source scripts/qc_env.sh
    [[ $QC_ENV == *DIT_QC=off*PREFILL_QC=off*LM_QC=off* ]]
  )
done
(
  export VOXCPM_DIT_QC=cpu_q8 DIT_QC_SCOPE=all DIT_QC_LAYERS=1,2
  source scripts/qc_env.sh
  [[ $QC_ENV == *DIT_QC=cpu_q8*DIT_QC_SCOPE=all*DIT_QC_LAYERS=1,2* ]]
)
if (export MODEL=${MODEL/q4_0/fp16} LM_QC=cpu_q4; source scripts/qc_env.sh); then exit 1; fi
if (MODEL=${MODEL/-distill/} DIT_QC=cpu_q4; source scripts/qc_env.sh); then exit 1; fi

if (MODEL=unknown-no-local-copy.gguf; source scripts/qc_env.sh); then exit 1; fi

(
  MODEL=${MODEL/q4_0/dit_fsq_lm10-f16-q4_0}
  PREFILL_QC=repack_only
  source scripts/qc_env.sh
  [[ $QC_ENV == *DIT_QC=off*PREFILL_QC=repack_only*LM_QC=off* ]]
)
if (LM_QC=repack_only; source scripts/qc_env.sh); then exit 1; fi
if (MODEL=${MODEL/q4_0/dit_fsq_lm10-f16-q4_0} PREFILL_QC=cpu_q8; source scripts/qc_env.sh); then exit 1; fi
(
  QC_ENV='VOXCPM_PREFILL_AUDIO_ONLY=on VOXCPM_VAE_REPACK=q8 VOXCPM_VAE_STREAM_DW=on VOXCPM_VAE_Q8_LANE=on'
  source scripts/qc_env.sh
  [[ $QC_ENV == *PREFILL_AUDIO_ONLY=on*VAE_REPACK=q8*VAE_STREAM_DW=on*VAE_Q8_LANE=on* ]]
)
for invalid in VAE_Q8_LANE=yes VAE_FUSE=true VAE_REPACK=q88 UNKNOWN=on PREFILL_QC=xxx LM_QC_SCOPE=foo DIT_QC_LAYERS=1,,2; do
  if (QC_ENV="VOXCPM_$invalid"; source scripts/qc_env.sh); then exit 1; fi
done
for repack in off q4; do
  if (QC_ENV="VOXCPM_VAE_REPACK=$repack VOXCPM_VAE_Q8_LANE=on"; source scripts/qc_env.sh); then exit 1; fi
done
