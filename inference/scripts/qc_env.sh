#!/usr/bin/env bash
# lint: no-set-e: 由调用脚本决定 errexit，配置错误显式返回
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../scripts/lib/model-paths.sh" || return 1
MODEL=${MODEL:-$CFG_DEPLOY}

# 由主机和 ADB 脚本 source。优先级为 QC_ENV、短变量名、VOXCPM_*、模型默认值。
# 只接受可直接传给 adb shell 的赋值，避免在远端解释任意 shell 语法。
# "哪个模型默认开哪组影子"只在这里和 tts_cli.h 决定，二者都以部署产物 CFG_DEPLOY 为键。
configure_qc() {
  local dit=cpu_q4 prefill=cpu_q8 lm=cpu_q4 item key value full
  local -a overrides
  local -A supplied=()
  local resolved="" expected=0
  local vae_repack=off vae_lane=off
  local root model profile name
  root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd) || return 1
  model="$root/models/$MODEL"
  # 与 model_profile 走同一规范化：迁移前的旧拼写或带目录前缀时仍是部署产物。
  name=$(canonical_model_name "${MODEL##*/}") || return 1
  if [[ -f $model ]]; then
    profile=$(
      cd "$root/model-export" || exit 1
      # shellcheck disable=SC1091
      source .venv/bin/activate || exit 1
      python "$root/inference/scripts/qc_model.py" "$model"
    ) || return 1
  else
    echo "未找到 $model，仅按标准文件名回退" >&2
    profile=$(model_profile "${MODEL##*/}") || return 1
  fi
  case "$profile" in
    off) dit=off; prefill=off; lm=off ;;
    official) dit=off ;;
    dit-only)
      dit=off
      if [[ $name == "$CFG_DEPLOY" ]]; then dit=cpu_q4; fi
      prefill=off; lm=off; expected=21 ;;
    distill-21)
      expected=21
      # 评测对其余模型保守：只复验默认部署产物的 DiT 重排。
      if [[ ${1:-} == eval && $name != "$CFG_DEPLOY" ]]; then dit=off; fi ;;
    *) return 1 ;;
  esac

  local -a keys=(DIT_MATMUL9 DIT_ROW_SPLIT DIT_QC DIT_QC_SCOPE DIT_QC_LAYERS PREFILL_QC PREFILL_QC_SCOPE PREFILL_QC_LAYERS LM_QC LM_QC_SCOPE LM_QC_LAYERS)
  local -A allowed=([DIT_MATMUL9]="off|f16|q8|all" [DIT_ROW_SPLIT]="off|even|auto" [DIT_QC]='off|cpu_q4|cpu_q8' [LM_QC]='off|cpu_q4|cpu_q8'
    [DIT_QC_SCOPE]='all|attn|mlp' [LM_QC_SCOPE]='all|attn|mlp' [PREFILL_QC_SCOPE]='all|attn|mlp|enc|no_enc'
    [DIT_QC_LAYERS]='[0-9]+(,[0-9]+)*' [LM_QC_LAYERS]='[0-9]+(,[0-9]+)*' [PREFILL_QC_LAYERS]='[0-9]+(,[0-9]+)*')
  local line pattern='^P0\(([A-Z_][A-Z0-9_]*), "([a-z0-9_|]+)"\)$'
  while IFS= read -r line; do
    [[ $line =~ $pattern ]] || { echo "无效的 P0 定义: $line" >&2; return 1; }
    key=${BASH_REMATCH[1]}
    allowed[$key]=${BASH_REMATCH[2]}
    if [[ $key != PREFILL_QC ]]; then keys+=("$key"); fi
  done < "$root/inference/src/p0-options.def" || return 1

  [[ ${QC_ENV:-} != *$'\n'* ]] || return 1
  read -r -a overrides <<< "${QC_ENV:-}"
  for item in "${overrides[@]}"; do
    if [[ ! $item =~ ^VOXCPM_([A-Z_][A-Z0-9_]*)=([a-zA-Z0-9_,]+)$ || -z ${allowed[${BASH_REMATCH[1]}]+x} ]]; then
      echo "无效的 QC_ENV 参数: $item" >&2
      return 1
    fi
    supplied[${BASH_REMATCH[1]}]=${BASH_REMATCH[2]}
  done
  for key in "${keys[@]}"; do
    full=VOXCPM_$key
    value=${supplied[$key]:-${!key:-${!full:-}}}
    case "$key" in
      DIT_QC) value=${value:-$dit} ;;
      PREFILL_QC) value=${value:-$prefill} ;;
      LM_QC) value=${value:-$lm} ;;
      DIT_QC_SCOPE) value=${value:-mlp} ;;
      LM_QC_SCOPE) [[ -n $value || ${1:-} != eval ]] || continue; value=${value:-mlp} ;;
      *) [[ -n $value ]] || continue ;;
    esac
    if [[ ! $value =~ ^(${allowed[$key]})$ ]]; then
      echo "无效的 $key=$value" >&2
      return 1
    fi
    if [[ $key == *_QC && $value != off && $value != repack_only ]] &&
       [[ $profile == off || ($profile == dit-only && $key != DIT_QC) ||
          ($profile == official && $key == DIT_QC) || ($key == PREFILL_QC && $value != cpu_q8) ]]; then
      echo "模型 $MODEL 不支持 $key=$value" >&2
      return 1
    fi
    if [[ $profile == dit-only && $dit != off ]] &&
       [[ ($key == DIT_QC_SCOPE && $value != mlp) || $key == DIT_QC_LAYERS ]]; then
      echo "上游保留 F16 时仅支持完整的 DiT MLP 重排" >&2
      return 1
    fi
    if [[ $key == DIT_QC ]]; then dit=$value; fi
    if [[ $key == VAE_REPACK ]]; then vae_repack=$value; fi
    if [[ $key == VAE_Q8_LANE ]]; then vae_lane=$value; fi
    resolved+="${resolved:+ }$full=$value"
  done
  source "$root/inference/scripts/lib/vae-options.sh" || return 1
  validate_vae_options "$vae_lane" "$vae_repack" || return 1
  # 输入 QC_ENV 和各短变量保持原样，切换模型时重新计算默认值。
  # shellcheck disable=SC2034  # 由 source 本文件的脚本读取
  QC_ARGS=$resolved
  QC_DIT=$dit
  QC_EXPECTED_COPIES=$expected
}
configure_qc "${1:-}" || return 1

# 候选数只能说明选中了矩阵，不能证明派生成功。逐字段比对，避免把 21 匹配为 2。
check_dit_shadow() {
  [[ $QC_DIT != off ]] || return 0
  local line field
  line=$(grep -F '[LocDiT] QC 影子派生（request=cpu_q8 scope=mlp）' || true)
  if [[ -z $line || $line == *$'\n'* ]]; then
    echo "GUARD FAIL: 需要唯一的 LocDiT Q8 MLP 派生日志，请检查 I8MM/REPACK" >&2
    return 1
  fi
  for field in q4_copy=0 q8_copy="$QC_EXPECTED_COPIES" q8_to_q4=0 f16_to_q4=0 f16_to_q8=0; do
    if [[ " $line " != *" $field "* ]]; then
      echo "GUARD FAIL: 缺少 $field，实际为 $line" >&2
      return 1
    fi
  done
}
