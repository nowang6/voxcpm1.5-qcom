#!/usr/bin/env bash
# QCS8550 固定配方。仅在脚本进程内加载，不改变调用方的默认环境。
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../config/model-defaults.env"

source "$(dirname "${BASH_SOURCE[0]}")/lib/vae-options.sh"
# 上传与验收哈希必须使用同一份二进制列表。按 load_profile 的声明取用，不比较组名。
profile_binaries() {
  binaries=(tts-bin voxcpm-prefill-forward)
  if [[ -n $replay_ref ]]; then binaries+=(voxcpm-dit-replay); fi
  if [[ $full_acceptance == 1 ]]; then
    binaries+=(pcm-sink-test prefill-audio-only-test repack-only-test
      dit-matmul9-test feat-matmul5-test prefill-matmul-test vae-repack-test vae-stream-kernel-test)
  fi
}

qcs_default_profile=P1D
profile_names=(deploy a12 R0 A1 A2 A3 A4 B1 B2 B3 B12 B4 AB P1A P1B P1C P1D)

canonical_profile() {
  case "$1" in
    pfull-a12) echo deploy ;;
    reference) echo R0 ;;
    baseline) echo AB ;;
    fast|P1-A) echo P1A ;;
    P1-B) echo P1B ;;
    P1-C) echo P1C ;;
    P1-D) echo P1D ;;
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
    deploy|a12|R0) ;;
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
    P1B) apply_features P1A; export VOXCPM_FEAT_MATMUL5=on ;;
    P1C) apply_features P1B; export VOXCPM_DIT_F16_PACK9=on ;;
    P1D) apply_features P1C; export VOXCPM_DIT_Q8_FUSE9=on ;;
    *) return 2 ;;
  esac
}

# 预设声明表：三类预设只差这些字段，验收、部署与计时脚本读字段而不比较组名。
#   spec_model / spec_dit_qc  产物与默认 DiT 影子
#   expect_profile            qc_model.py 对该产物应返回的策略
#   replay_ref                开环对拍参考（相对 inference/），空为跳过
#   dit_shapes                [dit-split] 须定稿的形状；全 F16 DiT 没有 Q8 的两种
#   full_acceptance           1 跑克隆/并行/团队与内核测试，0 只跑 L2/L4（及开环）
# shellcheck disable=SC2034 # 字段由 source 本文件的脚本读取
profile_declare() {
  local f16="1024x1024 1024x128 1024x4096 4096x1024" q8="32x1024 128x256"
  full_acceptance=1 replay_ref="../$QAT_FULL_REF" dit_shapes="$f16 $q8"
  expect_profile=dit-only spec_model=$CFG_DEPLOY spec_dit_qc=cpu_q4
  case "$1" in
    deploy) full_acceptance=0; replay_ref="../$CFG_TEACHER_REF" ;;
    a12)
      full_acceptance=0 replay_ref="" dit_shapes=$f16
      expect_profile=off spec_model=$CFG_A12 spec_dit_qc=off ;;
  esac
}

load_profile() {
  local key
  group=$(canonical_profile "$1") || return 2
  profile_declare "$group"
  # 清除继承来的层过滤、旧实验开关、画像和 trace，防止不同组之间串用。
  for key in "${!VOXCPM_@}"; do unset "$key"; done
  export VOXCPM_LM_QC=off VOXCPM_DIT_QC_SCOPE=mlp
  export VOXCPM_FEAT_MATMUL5=off
  export VOXCPM_DIT_F16_PACK9=off
  export VOXCPM_DIT_Q8_FUSE9=off
  export VOXCPM_DIT_MATMUL9=all VOXCPM_DIT_ROW_SPLIT=auto
  export VOXCPM_PREFILL_QC=off VOXCPM_PREFILL_FMLAL=off VOXCPM_PREFILL_AUDIO_ONLY=off
  export VOXCPM_VAE_REPACK=off VOXCPM_VAE_STREAM_DW=off VOXCPM_VAE_FUSE=off VOXCPM_VAE_Q8_LANE=off
  model=../models/$spec_model
  export VOXCPM_DIT_QC=$spec_dit_qc
  apply_features "$group" || return 2
  [[ $VOXCPM_LM_QC == off && $VOXCPM_PREFILL_QC =~ ^(off|repack_only)$ ]] || return 2
  # 部署候选只验默认配置；apply_features 不得改动 DiT 影子，开启时仅允许完整的 MLP 重排。
  [[ $full_acceptance == 1 || $VOXCPM_PREFILL_QC == off ]] || return 2
  [[ $VOXCPM_DIT_QC == "$spec_dit_qc" && ($VOXCPM_DIT_QC == off || $VOXCPM_DIT_QC_SCOPE == mlp) ]] || return 2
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
  if [[ " ${profiles[*]} " =~ " "(deploy|a12)" " && ${#profiles[@]} != 1 ]]; then
    echo 'deploy 和 a12 须各自单独运行' >&2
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
    load_profile "${1:-$qcs_default_profile}"
    echo "profile=$group model=$model"
    profile_env
  fi
fi
