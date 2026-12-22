#!/usr/bin/env bash
set -euo pipefail
unset QC_ENV
for key in {DIT,LM,PREFILL}_QC{,_SCOPE,_LAYERS}; do unset "$key" "VOXCPM_$key"; done
cd "$(dirname "$0")/.."
MODEL=voxcpm1.5-0.5b-distill-unified-q4_0.gguf
line='[LocDiT] QC 影子派生（request=cpu_q8 scope=mlp）：成功=21 跳过=0 q4_copy=0 q8_copy=21 q8_to_q4=0 f16_to_q4=0 f16_to_q8=0 buft=CPU_REPACK'
(
  source scripts/qc_env.sh
  [[ $DIT_QC == cpu_q4 ]]
  check_dit_shadow <<< "$line"
  for bad in "${line/q8_copy=21/q8_copy=9}" '[LocDiT] 仅重排 Q8 MLP（候选=21）' "${line/LocDiT/BaseLM}" "${line/q8_copy=21/q8_copy=210}" "${line/f16_to_q8=0/f16_to_q8=1}"; do
    if check_dit_shadow <<< "$bad"; then exit 1; fi
  done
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

# 模拟 adb 整条 Guard 路径，确认仅有候选日志绝不能放行。
adb() {
  [[ $* == *tts-bin* ]] || return 0
  printf '%s\n' '[slice] prefix_cond == frame_0000 cond' '[tts] 帧数=128 stop=1' \
    '[m5] frame0: mu cos=0.999500，latent cos=0.1（latent 对 base-ref 仅信息级）' \
    '[LocDiT] 仅重排 Q8 MLP（候选=21）' "$MOCK_LOG"
}
export -f adb
MOCK_LOG="$line" bash scripts/guard_device_l4.sh
if MOCK_LOG='' bash scripts/guard_device_l4.sh; then exit 1; fi
MOCK_LOG='' DIT_QC=off bash scripts/guard_device_l4.sh

# 有主机产物时，用无模型标识的别名核查 GGUF 元数据优先级。
if [[ -f ../models/$MODEL ]]; then
  (
    tmp=$(mktemp -d ../models/qc-test.XXXXXX)
    trap 'rm -f "$tmp/alias.gguf"; rmdir "$tmp"' EXIT
    ln -s "../$MODEL" "$tmp/alias.gguf"
    MODEL=${tmp##*/}/alias.gguf
    source scripts/qc_env.sh
    [[ $DIT_QC == cpu_q4 && $DIT_Q8_COPY_EXPECT == 21 ]]
  )
fi
qat=voxcpm1.5-0.5b-distill-qat-P-smoke-fsq_lm10-f16-q4_0.gguf
if [[ -f ../models/$qat ]]; then
  (
    MODEL=$qat
    source scripts/qc_env.sh
    [[ $QC_ENV == *DIT_QC=off*PREFILL_QC=off*LM_QC=off* ]]
  )
  (
    MODEL=$qat DIT_QC=cpu_q4
    source scripts/qc_env.sh
    [[ $QC_ENV == *DIT_QC=cpu_q4*PREFILL_QC=off*LM_QC=off* ]]
    check_dit_shadow <<< "$line"
  )
  if (MODEL=$qat DIT_QC=cpu_q4 DIT_QC_SCOPE=all; source scripts/qc_env.sh); then exit 1; fi
  if (MODEL=$qat LM_QC=cpu_q4; source scripts/qc_env.sh); then exit 1; fi
  if (MODEL=$qat PREFILL_QC=cpu_q8; source scripts/qc_env.sh); then exit 1; fi
fi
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
  QC_ENV='VOXCPM_PREFILL_AUDIO_ONLY=on VOXCPM_VAE_REPACK=q8 VOXCPM_VAE_STREAM_DW=on'
  source scripts/qc_env.sh
  [[ $QC_ENV == *PREFILL_AUDIO_ONLY=on*VAE_REPACK=q8*VAE_STREAM_DW=on* ]]
)
for invalid in VAE_FUSE=true VAE_REPACK=q88 UNKNOWN=on PREFILL_QC=xxx LM_QC_SCOPE=foo DIT_QC_LAYERS=1,,2; do
  if (QC_ENV="VOXCPM_$invalid"; source scripts/qc_env.sh); then exit 1; fi
done
