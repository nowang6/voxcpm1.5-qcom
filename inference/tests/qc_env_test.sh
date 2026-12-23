#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/qc_fixture.sh"
(
  unset MODEL
  source scripts/qc_env.sh
  [[ $MODEL == "$CFG_DEPLOY" && $QC_ARGS == *DIT_QC=cpu_q4*PREFILL_QC=off*LM_QC=off* ]]
)
for override in DIT_QC_SCOPE=all PREFILL_QC=cpu_q8 LM_QC=cpu_q4; do
  if (unset MODEL; export "${override?}"; source scripts/qc_env.sh); then exit 1; fi
done
(
  unset MODEL
  source "$ROOT/../eval/scripts/eval_config.sh"
  [[ $MODEL == "$CFG_DEPLOY" && $QC_ARGS == *DIT_QC=cpu_q4*PREFILL_QC=off*LM_QC=off* ]]
)
# 评测对非部署产物保守关闭 DiT 影子；部署产物的旧拼写仍识别为部署产物。
(
  MODEL=$CFG_Q4
  source "$ROOT/../eval/scripts/eval_config.sh"
  [[ $QC_ARGS == *DIT_QC=off*PREFILL_QC=off*LM_QC=off* ]]
)
(
  MODEL=voxcpm1.5-0.5b-distill-qat-P-full-fsq_mat19_gptq149_a12.gguf
  source "$ROOT/../eval/scripts/eval_config.sh"
  [[ $QC_ARGS == *DIT_QC=cpu_q4*PREFILL_QC=off*LM_QC=off* ]]
)
(
  export DIT_QC=cpu_q4
  MODEL=$CFG_Q4
  source "$ROOT/../eval/scripts/eval_config.sh"
  [[ $QC_ARGS == *DIT_QC=cpu_q4* ]]
)
(
  source scripts/qc_env.sh
  [[ $QC_DIT == cpu_q4 && $QC_EXPECTED_COPIES == 21 ]]
  MODEL=$CFG_A12
  source scripts/qc_env.sh
  [[ $QC_ARGS == *DIT_QC=off*PREFILL_QC=off*LM_QC=off* && $QC_EXPECTED_COPIES == 0 ]]
  [[ ! -v DIT_QC && ! -v QC_ENV && ! -v DIT_Q8_COPY_EXPECT ]]
  QC_ENV=VOXCPM_DIT_QC=off
  MODEL=$CFG_Q4
  source scripts/qc_env.sh
  [[ $QC_DIT == off && ! -v DIT_QC && $QC_ENV == VOXCPM_DIT_QC=off ]]
)
for legacy in distill-unified distill-qat-P-fixture cfg-qat-P-fixture; do
  (
    MODEL=voxcpm1.5-0.5b-$legacy-q4_0.gguf
    source scripts/qc_env.sh
    [[ $QC_DIT == cpu_q4 && $QC_EXPECTED_COPIES == 21 ]]
  )
done
# 部署产物的迁移别名与带目录前缀拼写须与规范名得到同一组默认值（与 model_profile 同一规范化）。
(
  MODEL=voxcpm1.5-0.5b-distill-qat-P-full-fsq_mat19_gptq149_a12.gguf
  source scripts/qc_env.sh
  [[ $QC_DIT == cpu_q4 && $QC_EXPECTED_COPIES == 21 ]]
  [[ $QC_ARGS == *DIT_QC=cpu_q4*PREFILL_QC=off*LM_QC=off* ]]
)
(
  MODEL=../models/$CFG_DEPLOY
  source scripts/qc_env.sh
  [[ $QC_DIT == cpu_q4 && $QC_ARGS == *DIT_QC=cpu_q4* ]]
)
(
  source scripts/qc_env.sh
  [[ $QC_DIT == cpu_q4 ]]
)
(
  export DIT_QC=off PREFILL_QC=off DIT_QC_SCOPE=all
  source scripts/qc_env.sh
  [[ $QC_ARGS == *'DIT_QC=off VOXCPM_DIT_QC_SCOPE=all VOXCPM_PREFILL_QC=off'* ]]
  check_dit_shadow </dev/null
)
(
  MODEL=${MODEL/cfg-k12_single_v1/official}
  source scripts/qc_env.sh
  [[ $QC_DIT == off ]]
)
(
  QC_ENV='VOXCPM_DIT_QC=off VOXCPM_LM_QC=cpu_q8'
  source scripts/qc_env.sh
  [[ $QC_DIT == off && $QC_ARGS == *LM_QC=cpu_q8* ]]
)
for suffix in fp16 dit_fsq_lm10 dit_fsq_lm10-f16-q4_0; do
  (
    MODEL=${MODEL/q4_0/$suffix}
    source scripts/qc_env.sh
    [[ $QC_ARGS == *DIT_QC=off*PREFILL_QC=off*LM_QC=off* ]]
  )
done
(
  export VOXCPM_DIT_QC=cpu_q8 DIT_QC_SCOPE=all DIT_QC_LAYERS=1,2
  source scripts/qc_env.sh
  [[ $QC_ARGS == *DIT_QC=cpu_q8*DIT_QC_SCOPE=all*DIT_QC_LAYERS=1,2* ]]
)
if (export MODEL=${MODEL/q4_0/fp16} LM_QC=cpu_q4; source scripts/qc_env.sh); then exit 1; fi
if (MODEL=${MODEL/cfg-k12_single_v1/official} DIT_QC=cpu_q4; source scripts/qc_env.sh); then exit 1; fi

if (MODEL=unknown-no-local-copy.gguf; source scripts/qc_env.sh); then exit 1; fi

(
  MODEL=${MODEL/q4_0/dit_fsq_lm10-f16-q4_0}
  PREFILL_QC=repack_only
  source scripts/qc_env.sh
  [[ $QC_ARGS == *DIT_QC=off*PREFILL_QC=repack_only*LM_QC=off* ]]
)
if (LM_QC=repack_only; source scripts/qc_env.sh); then exit 1; fi
if (MODEL=${MODEL/q4_0/dit_fsq_lm10-f16-q4_0} PREFILL_QC=cpu_q8; source scripts/qc_env.sh); then exit 1; fi
(
  QC_ENV='VOXCPM_PREFILL_AUDIO_ONLY=on VOXCPM_VAE_REPACK=q8 VOXCPM_VAE_STREAM_DW=on VOXCPM_VAE_Q8_LANE=on VOXCPM_FEAT_MATMUL5=on VOXCPM_DIT_F16_PACK9=on VOXCPM_DIT_Q8_FUSE9=on'
  source scripts/qc_env.sh
  [[ $QC_ARGS == *PREFILL_AUDIO_ONLY=on*VAE_REPACK=q8*VAE_STREAM_DW=on*VAE_Q8_LANE=on*FEAT_MATMUL5=on*DIT_F16_PACK9=on*DIT_Q8_FUSE9=on* ]]
)
for invalid in DIT_Q8_FUSE9=bad DIT_F16_PACK9=bad FEAT_MATMUL5=all VAE_Q8_LANE=yes VAE_FUSE=true VAE_REPACK=q88 UNKNOWN=on PREFILL_QC=xxx LM_QC_SCOPE=foo DIT_QC_LAYERS=1,,2; do
  if (QC_ENV="VOXCPM_$invalid"; source scripts/qc_env.sh); then exit 1; fi
done
for repack in off q4; do
  if (QC_ENV="VOXCPM_VAE_REPACK=$repack VOXCPM_VAE_Q8_LANE=on"; source scripts/qc_env.sh); then exit 1; fi
done

# 无主机副本时，与 qc_model_test.sh 的 P 布局相同，须允许显式重排。
for suffix in cfg-qat-P-fixture-fsq_lm10 distill-qat-P-fixture-fsq_lm10-f16-q4_0; do
  (
    MODEL=voxcpm1.5-0.5b-$suffix.gguf
    source scripts/qc_env.sh
    [[ $QC_ARGS == *DIT_QC=off*PREFILL_QC=off*LM_QC=off* && $QC_EXPECTED_COPIES == 21 ]]
  )
  (
    MODEL=voxcpm1.5-0.5b-$suffix.gguf
    DIT_QC=cpu_q4
    source scripts/qc_env.sh
    [[ $QC_ARGS == *DIT_QC=cpu_q4*PREFILL_QC=off*LM_QC=off* ]]
    check_dit_shadow <<< "$SHADOW_LOG"
    if check_dit_shadow </dev/null; then exit 1; fi
  )
  if (MODEL=voxcpm1.5-0.5b-$suffix.gguf LM_QC=cpu_q4; source scripts/qc_env.sh); then exit 1; fi
done
(
  MODEL=${MODEL/q4_0/dit_fsq_lm10-q4_0}
  source scripts/qc_env.sh
  [[ $QC_DIT == cpu_q4 && $QC_EXPECTED_COPIES == 21 ]]
)
for suffix in dit_fsq_lm10 dit_fsq_mat19; do
  (
    MODEL=voxcpm1.5-0.5b-official-$suffix.gguf
    source scripts/qc_env.sh
    [[ $QC_ARGS == *DIT_QC=off*PREFILL_QC=off*LM_QC=off* ]]
  )
done
(
  unset MODEL
  QC_ENV='VOXCPM_DIT_MATMUL9=all VOXCPM_DIT_ROW_SPLIT=off'
  source "$ROOT/../eval/scripts/eval_config.sh"
  [[ $QC_ENV == *DIT_MATMUL9=all*DIT_ROW_SPLIT=off* ]]
  QC_ENV='VOXCPM_DIT_ROW_SPLIT=invalid'
  if source scripts/qc_env.sh; then exit 1; fi
)
