#!/usr/bin/env bash
# CV3-Eval zero_shot 设备端批量推理编排（纯 CPU backend，自包含 eval/ 模块）：
#   推送 prompt_feats + manifest + 设备端 runner → nohup 后台跑 → 轮询进度 → 拉回 wavs
#
# 用法（工作目录任意，脚本自定位）:
#   eval/scripts/device_eval.sh push    # 推送 prompt_feats/manifest/runner（模型已推过则跳过）
#   eval/scripts/device_eval.sh start   # 锁频 + nohup 启动（断点续跑：已存在 wav 跳过）
#   eval/scripts/device_eval.sh status  # 查看进度（完成数 / 最近日志）
#   eval/scripts/device_eval.sh pull    # 拉回已完成 wavs 到本地 results/<campaign>/wavs
#   eval/scripts/device_eval.sh stop    # 终止设备端循环 + 恢复 governor
#
# 生成配置（run_device.sh.tmpl）：seed=42 cfg=2.0 threads=3 OMP_NUM_THREADS=3 taskset e0，--backend cpu；
# 默认 DiT cpu_q4 + scope=mlp，prefill cpu_q8，timesteps=10，原速。
#
# 可用环境变量覆盖：
#   EVAL_LANG=<zh|en|hard_zh|hard_en>  评测子集（默认 zh；勿用 LANG，会撞 locale 变量）
#   RESULTS_ROOT=<结果根>              默认 <eval>/results/<MODEL 去掉 gguf>
#   MODEL=<models/ 下的 gguf 文件名>   默认 voxcpm1-0.5b-distill-unified-q4_0.gguf
#   REPO_ROOT=<仓库根>                 默认脚本所在 eval/ 的上一级
#   DIT_QC / DIT_QC_SCOPE / DIT_QC_LAYERS / PREFILL_QC / TIMESTEPS
#                                    空值使用默认配置。关闭影子请传 DIT_QC=off 或 PREFILL_QC=off。
#   FRESH=1                           start 前清空设备端 out/ 与 ALL_DONE。
#                                    切换 EVAL_LANG 时必须置 1：out/ 是
#                                    单一目录，不同配置 uttid 同名会被断点续跑误跳过。
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
EVAL_DIR=$(cd "$SCRIPT_DIR/.." && pwd)
REPO_ROOT=${REPO_ROOT:-$(cd "$EVAL_DIR/.." && pwd)}

LANG_SUBSET=${EVAL_LANG:-zh}
MODEL=${MODEL:-voxcpm1-0.5b-distill-unified-q4_0.gguf}
TOK_MODEL=voxcpm-tokenizer.gguf

RESULTS_ROOT=${RESULTS_ROOT:-${EVAL_DIR}/results/${MODEL%.gguf}}
DECODE_ROOT=$(realpath -m -- "$RESULTS_ROOT/zero_shot")
RESULTS_DIR=$DECODE_ROOT/$LANG_SUBSET
MANIFEST=${EVAL_DIR}/data/manifests/${LANG_SUBSET}.tsv
FEATS_DIR=${EVAL_DIR}/data/prompt_feats/${LANG_SUBSET}

DEV_DIR=/data/local/tmp/voxcpm-mp
EV=$DEV_DIR/eval
RUNNER_PATTERN="$EV/[r]un_eval[.]sh"

# 生成配置 → runner 占位符（见文件头注释）
DIT_QC=${DIT_QC:-cpu_q4}
DIT_QC_SCOPE=${DIT_QC_SCOPE:-mlp}
DIT_QC_LAYERS=${DIT_QC_LAYERS-}
PREFILL_QC=${PREFILL_QC:-cpu_q8}
TIMESTEPS=${TIMESTEPS:-10}
DIT_ENV=${DIT_QC:+VOXCPM_DIT_QC=$DIT_QC}${DIT_QC_SCOPE:+ VOXCPM_DIT_QC_SCOPE=$DIT_QC_SCOPE}${DIT_QC_LAYERS:+ VOXCPM_DIT_QC_LAYERS=$DIT_QC_LAYERS}
PREFILL_ENV=${PREFILL_QC:+VOXCPM_PREFILL_QC=$PREFILL_QC}

# 推送成功的配置和已有音频的来源分别记录，切换语言时仍可取回上一轮结果。
case "$LANG_SUBSET" in
  zh|en|hard_zh|hard_en) ;;
  *) echo "不支持的 EVAL_LANG=$LANG_SUBSET" >&2; exit 2 ;;
esac
config_hash=$(printf '%s\n' "$MODEL" "$DIT_ENV" "$PREFILL_ENV" "$TIMESTEPS" | sha256sum | cut -d' ' -f1)
campaign="$LANG_SUBSET-$config_hash"

require_idle() {
  local runner_pids
  runner_pids=$(adb shell "pgrep -f '$RUNNER_PATTERN' || [ \$? -eq 1 ]")
  if [[ -n $runner_pids ]]; then
    echo "设备端 run_eval.sh 正在运行，拒绝 $cmd（FRESH=${FRESH:-0}），请等待完成或先 stop" >&2
    exit 1
  fi
}

require_campaign() {
  if ! adb shell "grep -Fxq '$campaign' '$1'"; then
    echo "设备端 $1 与 $LANG_SUBSET 的配置不符或标记缺失。$2" >&2
    exit 1
  fi
}

cmd="${1:-}"; shift || true
case "$cmd" in

push)
  require_idle
  adb shell "mkdir -p $EV/out && rm -f $EV/pushed"
  adb shell "[ -f $DEV_DIR/model/$MODEL ]" || \
    adb push "$REPO_ROOT/models/$MODEL" "$DEV_DIR/model/"
  adb shell "[ -f $DEV_DIR/model/$TOK_MODEL ]" || \
    adb push "$REPO_ROOT/models/$TOK_MODEL" "$DEV_DIR/model/"
  adb push "$MANIFEST" "$EV/eval_manifest.tsv"
  adb shell "rm -rf $EV/prompt_feats"
  adb push "$FEATS_DIR" "$EV/prompt_feats"
  # runner 按当前配置实例化后推送（占位符替换）
  runner=$(mktemp)
  trap 'rm -f "$runner"' EXIT
  sed -e "s/__MODEL__/$MODEL/g" \
      -e "s/__DIT_ENV__/$DIT_ENV/g" \
      -e "s/__PREFILL_ENV__/$PREFILL_ENV/g" \
      -e "s/__TIMESTEPS__/$TIMESTEPS/g" \
      "$SCRIPT_DIR/run_device.sh.tmpl" > "$runner"
  adb push "$runner" "$EV/run_eval.sh"
  adb shell "echo '$campaign' > $EV/pushed"
  echo "push 完成（MODEL=$MODEL, LANG=$LANG_SUBSET, 生成配置=[$DIT_ENV $PREFILL_ENV ts=$TIMESTEPS], 结果目录=$RESULTS_DIR）"
  ;;

start)
  adb root >/dev/null
  require_idle
  require_campaign "$EV/pushed" "请先 push 当前配置。"
  if [ "${FRESH:-0}" = 1 ]; then
    echo "FRESH=1：清空设备端 out/ 与 ALL_DONE"
    adb shell "rm -rf $EV/out $EV/ALL_DONE && mkdir -p $EV/out"
  fi
  # 只允许空目录认领新配置，拒绝给旧版无标记的音频补写来源。
  adb shell "files=\$(ls -A $EV/out) || exit 1; if [ -z \"\$files\" ]; then echo '$campaign' > $EV/out/.campaign; fi"
  require_campaign "$EV/out/.campaign" "请先取回旧结果，再用 FRESH=1 start。"
  adb shell 'for c in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do echo performance > $c; done'
  # </dev/null：nohup 后台进程会持有 adb shell 会话导致命令不返回
  adb shell "cd $DEV_DIR && nohup sh $EV/run_eval.sh >/dev/null 2>&1 &" </dev/null
  sleep 2
  adb shell "pgrep -f '$RUNNER_PATTERN'" >/dev/null && echo "已启动（nohup 后台）" || { echo "启动失败"; exit 1; }
  ;;

status)
  require_campaign "$EV/out/.campaign" "请核对当前评测配置。"
  done_n=$(adb shell "ls $EV/out/*.wav 2>/dev/null | wc -l" | tr -d '\r')
  total=$(wc -l < "$MANIFEST")
  echo "进度[$LANG_SUBSET]: $done_n / $total"
  adb shell "tail -3 $EV/eval.log 2>/dev/null"
  adb shell "[ -f $EV/ALL_DONE ] && echo ALL_DONE || true"
  ;;

pull)
  require_campaign "$EV/out/.campaign" "拒绝拉取，请核对音频所属的评测配置。"
  mkdir -p "$RESULTS_DIR/wavs"
  # 逐个 pull 已完成的 wav（设备端文件名即 uttid.wav，wavs/ 需扁平）
  adb shell "ls $EV/out/*.wav 2>/dev/null" | tr -d '\r' | while read -r f; do
    base=$(basename "$f")
    [ -f "$RESULTS_DIR/wavs/$base" ] || adb pull "$f" "$RESULTS_DIR/wavs/$base" >/dev/null
  done
  echo "本地 wavs: $(ls "$RESULTS_DIR/wavs" | wc -l)（$RESULTS_DIR/wavs）"
  printf '评分: cd %q && source .venv/bin/activate && bash eval_all.sh --decode-root %q --langs %q\n' "$EVAL_DIR" "$DECODE_ROOT" "$LANG_SUBSET"
  ;;

stop)
  adb shell "pkill -f '$RUNNER_PATTERN'; pkill -f '[t]ts-bin'" || true
  adb shell 'for c in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do echo walt > $c; done'
  echo "已停止并恢复 governor"
  ;;

*) echo "用法: $0 {push|start|status|pull|stop}" >&2; exit 1 ;;
esac
