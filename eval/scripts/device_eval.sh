#!/usr/bin/env bash
# CV3-Eval zero_shot 设备端批量推理编排（纯 CPU backend，自包含 eval/ 模块）：
#   推送 prompt_feats + manifest + 设备端 runner → nohup 后台跑 → 轮询进度 → 拉回 wavs
#
# 用法（工作目录任意，脚本自定位）:
#   eval/scripts/device_eval.sh push    # 推送 prompt_feats/manifest/runner（模型已推过则跳过）
#   eval/scripts/device_eval.sh start   # 锁频 + nohup 启动（断点续跑：已存在 wav 跳过）
#   eval/scripts/device_eval.sh status  # 查看进度（完成数 / 最近日志）
#   eval/scripts/device_eval.sh wait    # 等待完成并保存本子集日志
#   eval/scripts/device_eval.sh pull    # 拉回已完成 wavs 到本地 results/<campaign>/wavs
#   eval/scripts/device_eval.sh stop    # 终止设备端循环 + 恢复 governor
#
# 生成配置（run_device.sh.tmpl）：seed=42 cfg=2.0 threads=3 OMP_NUM_THREADS=3 taskset e0，--backend cpu；
# 默认部署产物仅重排 DiT MLP（cpu_q4 + mlp），prefill、LM 影子关闭；其他模型三影子均关闭。timesteps=10，原速。
#
# 可用环境变量覆盖：
#   EVAL_LANG=<zh|en|hard_zh|hard_en>  评测子集（默认 zh；勿用 LANG，会撞 locale 变量）
#   RESULTS_ROOT=<结果根>              默认 <eval>/results/<MODEL 去掉 gguf>
#   MODEL=<models/ 下的 gguf 文件名>   默认 pfull-a12，仅重排 DiT MLP
#   REPO_ROOT=<仓库根>                 默认脚本所在 eval/ 的上一级
#   DIT_QC / DIT_QC_SCOPE / DIT_QC_LAYERS / PREFILL_QC / LM_QC / TIMESTEPS
#                                    空值使用默认配置。
#   FRESH=1                           start 前清空设备端 out/ 与 ALL_DONE。
#                                    切换 EVAL_LANG 时必须置 1：out/ 是
#                                    单一目录，不同配置 uttid 同名会被断点续跑误跳过。
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
EVAL_DIR=$(cd "$SCRIPT_DIR/.." && pwd)
REPO_ROOT=${REPO_ROOT:-$(cd "$EVAL_DIR/.." && pwd)}

LANG_SUBSET=${EVAL_LANG:-zh}
source "$SCRIPT_DIR/eval_config.sh" || exit 1
TOK_MODEL=voxcpm-tokenizer.gguf

RESULTS_ROOT=${RESULTS_ROOT:-${EVAL_DIR}/results/${MODEL%.gguf}}
DECODE_ROOT=$(realpath -m -- "$RESULTS_ROOT/zero_shot")
RESULTS_DIR=$DECODE_ROOT/$LANG_SUBSET
MANIFEST=${EVAL_DIR}/data/manifests/${LANG_SUBSET}.tsv
FEATS_DIR=${EVAL_DIR}/data/prompt_feats/${LANG_SUBSET}

DEV_DIR=/data/local/tmp/voxcpm-mp
EV=$DEV_DIR/eval
RUNNER_PATTERN="$EV/[r]un_eval[.]sh"

# 推送成功的配置和已有音频的来源分别记录，切换语言时仍可取回上一轮结果。
case "$LANG_SUBSET" in
  zh|en|hard_zh|hard_en) ;;
  *) echo "不支持的 EVAL_LANG=$LANG_SUBSET" >&2; exit 2 ;;
esac
campaign=$(eval_campaign "$LANG_SUBSET")

runner_alive() {
  # Android 16 的 adb 会话各自持有 PID 命名空间，跨会话 pgrep/ps/kill 均不可见；
  # 保留给能直接探测到的构建使用，探测不到不代表 runner 已退出。
  local runner_pids
  runner_pids=$(adb shell "pgrep -f '$RUNNER_PATTERN' || [ \$? -eq 1 ]")
  [[ -n $runner_pids ]]
}

require_idle() {
  if runner_alive; then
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
  adb shell "mkdir -p $EV/out && rm -f $EV/pushed $EV/runner.pid"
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
  render_eval_runner -e "s|^DEV_DIR=.*|DEV_DIR=$DEV_DIR|" > "$runner"
  adb push "$runner" "$EV/run_eval.sh"
  adb shell "echo '$campaign' > $EV/pushed"
  echo "push 完成（MODEL=$MODEL, LANG=$LANG_SUBSET, 生成配置=[$QC_ENV ts=$TIMESTEPS], 结果目录=$RESULTS_DIR）"
  ;;

start)
  adb root >/dev/null
  require_idle
  require_campaign "$EV/pushed" "请先 push 当前配置。"
  if [ "${FRESH:-0}" = 1 ]; then
    echo "FRESH=1：清空设备端 out/ 与 ALL_DONE"
    adb shell "rm -rf $EV/out $EV/ALL_DONE $EV/eval.log && mkdir -p $EV/out"
  fi
  # 只允许空目录认领新配置，拒绝给旧版无标记的音频补写来源。
  adb shell "files=\$(ls -A $EV/out) || exit 1; if [ -z \"\$files\" ]; then echo '$campaign' > $EV/out/.campaign; fi"
  require_campaign "$EV/out/.campaign" "请先取回旧结果，再用 FRESH=1 start。"
  adb shell 'for c in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do echo performance > $c; done'
  # Android 16 上 adbd 的会话在设备端后台子进程存续期间不关闭，前台 adb 客户端
  # 会陪跑整个生成过程。把客户端放到主机后台让 start 立即返回；runner 仍在设备端
  # nohup 脱离会话，USB 抖动不致中断。跨会话无法 pgrep/kill，以 runner 启动即写的
  # PID 文件（跨会话可读）确认已拉起；若 runner 随后死亡，由调用方的停滞检测兜底。
  adb shell "touch $EV/eval.log && rm -f $EV/runner.pid $EV/STOP $EV/ALL_DONE"
  nohup adb shell "cd $DEV_DIR && nohup sh $EV/run_eval.sh >/dev/null 2>&1 </dev/null &" </dev/null >/dev/null 2>&1 &
  started=0
  for _ in 1 2 3 4 5 6 7 8 9 10; do
    sleep 1
    if adb shell "test -f $EV/runner.pid"; then started=1; break; fi
  done
  [[ $started == 1 ]] && echo "已启动（nohup 后台，pid=$(adb shell cat $EV/runner.pid | tr -d '\r')）" || { echo "启动失败"; exit 1; }
  ;;

wait)
  require_campaign "$EV/out/.campaign" "请核对当前评测配置。"
  last_sig=""
  stalled=0
  while ! adb shell "test -f $EV/ALL_DONE"; do
    sig=$(adb shell "ls $EV/out | wc -l; wc -c < $EV/eval.log" | tr -d "\r")
    if [[ $sig == "$last_sig" ]]; then
      stalled=$((stalled + 1))
      if (( stalled >= 24 )); then echo "设备端 runner 12 分钟无进展" >&2; exit 1; fi
    else
      stalled=0
      last_sig=$sig
    fi
    sleep 30
  done
  adb shell "test ! -f $EV/STOP" || exit 1
  mkdir -p "$RESULTS_ROOT"
  adb pull "$EV/eval.log" "$RESULTS_ROOT/$LANG_SUBSET.log"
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
  # 跨会话无法 kill，runner 每轮开头检查 STOP 文件自行退出（当前样本跑完为止）。
  adb shell "touch $EV/STOP"
  adb shell "pkill -f '$RUNNER_PATTERN'; pkill -f '[t]ts-bin'" || true
  adb shell 'for c in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do echo walt > $c; done'
  echo "已停止并恢复 governor"
  ;;

*) echo "用法: $0 {push|start|wait|status|pull|stop}" >&2; exit 1 ;;
esac
