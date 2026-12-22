#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/qc_fixture.sh"
(
  source scripts/qc_env.sh
  [[ $DIT_QC == cpu_q4 ]]
  check_dit_shadow <<< "$SHADOW_LOG"
  for bad in "${SHADOW_LOG/q8_copy=21/q8_copy=9}" '[LocDiT] 仅重排 Q8 MLP（候选=21）' "${SHADOW_LOG/LocDiT/BaseLM}" "${SHADOW_LOG/q8_copy=21/q8_copy=210}" "${SHADOW_LOG/f16_to_q8=0/f16_to_q8=1}"; do
    if check_dit_shadow <<< "$bad"; then exit 1; fi
  done
)
# 模拟 adb 整条 Guard 路径，确认仅有候选日志绝不能放行。
run_guard() (
  adb() {
    [[ $* == *tts-bin* ]] || return 0
    if [[ $scenario != missing-cond ]]; then
      echo '[slice] prefix_cond == frame_0000 cond'
    fi
    echo "[tts] 帧数=$frames stop=$stop"
    echo "[m5] frame0: mu cos=$mu，latent cos=0.1（latent 对 base-ref 仅信息级）"
    echo '[LocDiT] 仅重排 Q8 MLP（候选=21）'
    echo "$shadow"
  }
  export scenario frames stop mu shadow
  export -f adb
  bash -c 'declare -F adb >/dev/null || exit 1; source "$0"' scripts/guard_device_l4.sh
)
scenario=normal frames=100 stop=1 mu=0.999 shadow=$SHADOW_LOG
run_guard
shadow='' DIT_QC=off run_guard
for scenario in missing-shadow missing-cond no-stop short low-mu; do
  (
    case $scenario in
      missing-shadow) shadow='' ;;
      no-stop) stop=0 ;;
      short) frames=99 ;;
      low-mu) mu=0.998999 ;;
    esac
    if run_guard; then
      echo "Guard 误放行 $scenario" >&2
      exit 1
    fi
  )
done
