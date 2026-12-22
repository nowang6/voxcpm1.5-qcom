#!/usr/bin/env bash
# 串行和并行评测共用。保留调用者的 errexit 设置。
# lint: no-set-e: run_full_eval.sh 自行检查各阶段退出码
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../config/model-defaults.env" || return 1

MODEL=${MODEL:-$CFG_DEPLOY}
# DiT 影子的模型默认值由 qc_env.sh 的 eval 模式决定：部署产物重排 MLP，其余关闭。
PREFILL_QC=${PREFILL_QC:-${VOXCPM_PREFILL_QC:-off}}
LM_QC=${LM_QC:-${VOXCPM_LM_QC:-off}}
TIMESTEPS=${TIMESTEPS:-10}
# 保留旧版配置串顺序，未指定 LM_QC_SCOPE 时沿用运行时默认值，避免改变已有任务哈希。
source "$(dirname "${BASH_SOURCE[0]}")/../../inference/scripts/qc_env.sh" eval || return 1
export QC_ENV="$QC_ARGS"

eval_campaign() {
  local config_hash
  config_hash=$(printf '%s\n' "$MODEL" "$QC_ENV" "$TIMESTEPS" | sha256sum | cut -d' ' -f1) || return 1
  printf '%s-%s' "$1" "$config_hash"
}

render_eval_runner() {
  sed -e "s/__MODEL__/$MODEL/g" \
      -e "s/__QC_ENV__/$QC_ENV/g" \
      -e "s/__TIMESTEPS__/$TIMESTEPS/g" \
      "$@" "$SCRIPT_DIR/run_device.sh.tmpl"
}

# 旧版任务没有模型配置记录。仅允许明确指定子集、完成且清单逐分片匹配的任务。
check_parallel_campaign() {
  local lang=$1 runners=$2 expected=$3 marker i local_hash remote_hash
  marker=$(adb shell "if [ -f $DEV_EVAL/parallel.campaign ]; then cat $DEV_EVAL/parallel.campaign; else echo MISSING; fi" | tr -d '\r') || return 1
  if [[ $marker != MISSING ]]; then
    [[ $marker == "$expected" ]] && return 0
    echo "并行任务与当前子集、模型、影子配置或并发数不符，请先核对并取回设备结果" >&2
    return 1
  fi
  echo "旧并行任务缺少来源标记。请核实模型和配置，确认后设置 LEGACY_PARALLEL_LANG=$lang 拉回已完成的任务。" >&2
  [[ ${LEGACY_PARALLEL_LANG:-} == "$lang" ]] || return 1
  adb shell "set -- $DEV_EVAL/out_*; [ \$# -eq $runners ] && set -- $DEV_EVAL/ALL_DONE_* && [ \$# -eq $runners ]" || return 1
  for ((i=0; i<runners; ++i)); do
    local_hash=$(split -n "r/$((i+1))/$runners" "$MANIFEST_TSV/$lang.tsv" | md5sum | cut -d' ' -f1) || return 1
    remote_hash=$(adb shell "test -f $DEV_EVAL/ALL_DONE_$i && md5sum $DEV_EVAL/eval_manifest_$i.tsv" | cut -d' ' -f1) || return 1
    [[ $local_hash == "$remote_hash" ]] || { echo "旧任务分片 $i 与 $lang 不符" >&2; return 1; }
  done
}
