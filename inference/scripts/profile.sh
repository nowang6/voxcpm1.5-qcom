#!/usr/bin/env bash
# QCS8550 固定配方。仅在脚本进程内加载，不改变调用方的默认环境。
set -euo pipefail

source "$(dirname "${BASH_SOURCE[0]}")/lib/vae-options.sh"
# 上传与验收哈希必须使用同一份二进制列表。
profile_binaries() {
  binaries=(tts-bin voxcpm-prefill-forward)
  if [[ $group != deploy ]]; then
    binaries+=(voxcpm-dit-replay pcm-sink-test prefill-audio-only-test repack-only-test
      prefill-matmul-test vae-repack-test vae-stream-kernel-test)
  fi
}

profile_names=(deploy R0 A1 A2 A3 A4 B1 B2 B3 B12 B4 AB P1A)

canonical_profile() {
  case "$1" in
    reference) echo R0 ;;
    baseline) echo AB ;;
    fast|P1-A) echo P1A ;;
    *)
      local name
      for name in "${profile_names[@]}"; do
        if [[ $name == "$1" ]]; then echo "$name"; return; fi
      done
      echo "未知预设 $1" >&2
      return 2 ;;
  esac
}

apply_features() {
  case "$1" in
    deploy|R0) ;;
    A1) export VOXCPM_PREFILL_QC=repack_only ;;
    A2) export VOXCPM_PREFILL_FMLAL=on ;;
    A3) export VOXCPM_PREFILL_AUDIO_ONLY=on ;;
    A4) apply_features A1; apply_features A2; apply_features A3 ;;
    B1) export VOXCPM_VAE_REPACK=q8 ;;
    B2) export VOXCPM_VAE_REPACK=q4 ;;
    B3) export VOXCPM_VAE_STREAM_DW=on ;;
    B12) export VOXCPM_VAE_REPACK=all ;;
    B4) apply_features B12; apply_features B3; export VOXCPM_VAE_FUSE=on ;;
    AB) apply_features A4; apply_features B4 ;;
    P1A) apply_features AB; export VOXCPM_VAE_Q8_LANE=on ;;
    *) return 2 ;;
  esac
}

load_profile() {
  local key
  group=$(canonical_profile "$1") || return 2
  # 清除继承来的层过滤、旧实验开关、画像和 trace，防止不同组之间串用。
  for key in "${!VOXCPM_@}"; do unset "$key"; done
  export VOXCPM_LM_QC=off VOXCPM_DIT_QC_SCOPE=mlp
  export VOXCPM_DIT_MATMUL9=all VOXCPM_DIT_ROW_SPLIT=auto
  export VOXCPM_PREFILL_QC=off VOXCPM_PREFILL_FMLAL=off VOXCPM_PREFILL_AUDIO_ONLY=off
  export VOXCPM_VAE_REPACK=off VOXCPM_VAE_STREAM_DW=off VOXCPM_VAE_FUSE=off VOXCPM_VAE_Q8_LANE=off
  if [[ $group == deploy ]]; then
    model=../models/voxcpm1.5-0.5b-distill-unified-dit_fsq_lm10-f16-q4_0.gguf
    export VOXCPM_DIT_QC=off
  else
    model=../models/voxcpm1.5-0.5b-distill-qat-P-smoke-fsq_lm10-f16-q4_0.gguf
    export VOXCPM_DIT_QC=cpu_q4
  fi
  apply_features "$group" || return 2
  [[ $VOXCPM_LM_QC == off && $VOXCPM_PREFILL_QC =~ ^(off|repack_only)$ ]] || return 2
  if [[ $group == deploy ]]; then
    [[ $VOXCPM_DIT_QC == off && $VOXCPM_PREFILL_QC == off ]] || return 2
  else
    [[ $VOXCPM_DIT_QC == cpu_q4 && $VOXCPM_DIT_QC_SCOPE == mlp ]] || return 2
  fi
  validate_vae_options "$VOXCPM_VAE_Q8_LANE" "$VOXCPM_VAE_REPACK" || return 2
  # shellcheck disable=SC2034 # 由板端脚本读取
  dir="../results/$group"
}

profile_env() {
  env | LC_ALL=C sort | grep '^VOXCPM_'
}

select_profiles() {
  local name
  profiles=()
  for name in "$@"; do
    load_profile "$name" || return 2
    [[ " ${profiles[*]} " == *" $group "* ]] || profiles+=("$group")
  done
  if [[ " ${profiles[*]} " == *" deploy "* && ${#profiles[@]} != 1 ]]; then
    echo 'deploy 须单独运行' >&2
    return 2
  fi
}

# 从已展开的环境生成 TSV，列顺序与 config.txt 一致。
profile_table() (
  local name
  for name in "$@"; do
    load_profile "$name"
    printf '%s\t%s\n' "$group" "${model##*/}"
    profile_env
  done | awk -F= '
    !/^VOXCPM_/ {row++; lines[row]=$0; next}
    {
      if (NF<2 || seen[row,$1]++ || index($0,"\t")) bad=1
      if (row==1) keys[++n]=$1
      values[row,$1]=substr($0,length($1)+2)
      count[row]++
    }
    END {
      for(j=1;j<=n;j++) header=header "\t" substr(keys[j],8)
      for(i=1;i<=row;i++) {
        if(count[i]!=n || !n) bad=1
        for(j=1;j<=n;j++) {
          if(!seen[i,keys[j]]) bad=1
          lines[i]=lines[i] "\t" values[i,keys[j]]
        }
      }
      if(bad) {print "预设环境键缺失、重复或不一致" > "/dev/stderr"; exit 1}
      print "profile\tmodel" header
      for(i=1;i<=row;i++) print lines[i]
    }'
)

if [[ ${BASH_SOURCE[0]} == "$0" ]]; then
  if [[ ${1:-} == --list ]]; then
    profile_table "${profile_names[@]}"
  else
    load_profile "${1:-deploy}"
    echo "profile=$group model=$model"
    profile_env
  fi
fi
