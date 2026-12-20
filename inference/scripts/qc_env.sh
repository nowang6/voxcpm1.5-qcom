#!/usr/bin/env bash
set -euo pipefail

# 由主机和 ADB 脚本 source。优先级为 QC_ENV、短变量名、VOXCPM_*、模型默认值。
# 只接受可直接传给 adb shell 的赋值，避免在远端解释任意 shell 语法。
configure_qc() {
  local dit=cpu_q4 prefill=cpu_q8 lm=cpu_q4 item key value full
  local -a overrides
  case "${MODEL##*/}" in
    *-f16-q4_0.gguf|*-fp16.gguf) dit=off; prefill=off; lm=off ;;
    voxcpm1.5-*-distill-*) DIT_Q8_COPY_EXPECT=21 ;;
    voxcpm1-*-distill-*) DIT_Q8_COPY_EXPECT=9 ;;
    *) dit=off ;;  # 官方 DiT 不走蒸馏精度保护
  esac

  read -r -a overrides <<< "${QC_ENV:-}"
  for item in "${overrides[@]}"; do
    if [[ ! $item =~ ^VOXCPM_((DIT|LM|PREFILL)_QC(_SCOPE|_LAYERS)?)=([a-zA-Z0-9_,]+)$ ]]; then
      echo "无效的 QC_ENV 参数: $item" >&2
      return 1
    fi
    printf -v "${BASH_REMATCH[1]}" '%s' "${BASH_REMATCH[4]}"
  done
  QC_ENV=
  for key in DIT_QC DIT_QC_SCOPE PREFILL_QC PREFILL_QC_SCOPE LM_QC LM_QC_SCOPE DIT_QC_LAYERS PREFILL_QC_LAYERS LM_QC_LAYERS; do
    full=VOXCPM_$key
    value=${!key:-${!full:-}}
    case "$key" in
      DIT_QC) value=${value:-$dit} ;;
      PREFILL_QC) value=${value:-$prefill} ;;
      LM_QC) value=${value:-$lm} ;;
      DIT_QC_SCOPE|LM_QC_SCOPE) value=${value:-mlp} ;;
      *) [[ -n $value ]] || continue ;;
    esac
    if [[ ! $value =~ ^[a-zA-Z0-9_,]+$ ]] || [[ $key == *_QC && ! $value =~ ^(off|cpu_q4|cpu_q8)$ ]]; then
      echo "无效的 $key=$value" >&2
      return 1
    fi
    if [[ $key == *_QC && $value != off ]] &&
       [[ $lm == off || ($key == DIT_QC && $dit == off) || ($key == PREFILL_QC && $value != cpu_q8) ]]; then
      echo "模型 $MODEL 不支持 $key=$value" >&2
      return 1
    fi
    if [[ $key == DIT_QC ]]; then DIT_QC=$value; fi
    QC_ENV+="${QC_ENV:+ }$full=$value"
  done
}
configure_qc || return 1

# 候选数只能说明选中了矩阵，不能证明派生成功。逐字段比对，避免把 21 匹配为 2。
check_dit_shadow() {
  [[ $DIT_QC != off ]] || return 0
  local line field
  line=$(grep -F '[LocDiT] QC 影子派生（request=cpu_q8 scope=mlp）' || true)
  if [[ -z $line || $line == *$'\n'* ]]; then
    echo "GUARD FAIL: 需要唯一的 LocDiT Q8 MLP 派生日志，请检查 I8MM/REPACK" >&2
    return 1
  fi
  for field in q4_copy=0 q8_copy="$DIT_Q8_COPY_EXPECT" q8_to_q4=0 f16_to_q4=0 f16_to_q8=0; do
    if [[ " $line " != *" $field "* ]]; then
      echo "GUARD FAIL: 缺少 $field，实际为 $line" >&2
      return 1
    fi
  done
}
