#!/usr/bin/env bash
# 全子集设备端精度测试编排：按顺序跑完每个子集（设备生成 → 拉回），每拉回一个子集
# 就后台起一次主机侧评分（WER/CER + SIM + DNSMOS），设备不因评分而空转。
#
# 用法（eval/ 目录下，.venv 已激活）:
#   EVAL_LANGS="hard_zh hard_en zh en" MODEL=... bash scripts/run_full_eval.sh
#
# 环境变量:
#   EVAL_LANGS  子集列表，空格分隔（默认 "hard_zh hard_en zh en"，难集先跑便于早出结论）
#   MODEL       models/ 下的 gguf 文件名（默认 voxcpm1-0.5b-distill-unified-q4_0.gguf）
#   ASR_NJOBS   ASR 并行进程数，每进程一张 GPU（默认 2）
#   RUNNERS     设备端并行 runner 数（默认 1）。>1 时 manifest 轮转拆 N 份，所有 runner 共享
#               CPU5～7，输出到 out_i/，完成标记 ALL_DONE_i。
#   LOG_DIR     日志目录（默认 <RESULTS_ROOT>/logs）
# 退出码：0 = 全部子集生成 + 评分完成；非 0 = 有子集生成超时/失败或评分失败。
#
# 断线恢复（ orchestrator 被杀/会话断后重跑本脚本即可）：
#   - 评分已 rc=0 的子集整体跳过；
#   - 设备端正在续跑同子集（串行: manifest md5 一致 + run_eval.sh 存活）→ 只续等；
#   - 并行残留 out_*/ALL_DONE_* → 只续等。
# lint: no-set-e —— 编排脚本按阶段自行处理退出码（见上方「退出码」约定）
set -uo pipefail

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
EVAL_DIR=$(cd "$SCRIPT_DIR/.." && pwd)
MODEL=${MODEL:-voxcpm1-0.5b-distill-unified-q4_0.gguf}
EVAL_LANGS=${EVAL_LANGS:-"hard_zh hard_en zh en"}
ASR_NJOBS=${ASR_NJOBS:-2}
RUNNERS=${RUNNERS:-1}
RESULTS_ROOT=${RESULTS_ROOT:-$EVAL_DIR/results/${MODEL%.gguf}}
LOG_DIR=${LOG_DIR:-$RESULTS_ROOT/logs}
DEV_EVAL=/data/local/tmp/voxcpm-mp/eval
MANIFEST_TSV=$EVAL_DIR/data/manifests
FEATS=$EVAL_DIR/data/prompt_feats
mkdir -p "$LOG_DIR"

# ---- 并行生成：拆 manifest → N runner（out_i/ + ALL_DONE_i） ----
parallel_fresh_start() {
  local lang=$1 i chunk
  echo "[$lang] 并行启动 $RUNNERS 个 runner"
  adb shell "rm -rf $DEV_EVAL/out_* $DEV_EVAL/ALL_DONE_* $DEV_EVAL/eval_manifest_*.tsv $DEV_EVAL/run_eval_*.sh; mkdir -p $DEV_EVAL" || return 1
  for i in $(seq 0 $((RUNNERS - 1))); do adb shell "mkdir -p $DEV_EVAL/out_$i"; done
  # 轮转拆分保证各 runner 句数均衡
  rm -f /tmp/evalchunk_*
  split -n "r/$RUNNERS" -d --suffix-length=2 "$MANIFEST_TSV/$lang.tsv" /tmp/evalchunk_
  adb shell "rm -rf $DEV_EVAL/prompt_feats"
  adb push "$FEATS/$lang" "$DEV_EVAL/prompt_feats" >/dev/null || return 1
  for i in $(seq 0 $((RUNNERS - 1))); do
    chunk=$(printf "/tmp/evalchunk_%02d" "$i")
    [ -f "$chunk" ] || continue
    adb push "$chunk" "$DEV_EVAL/eval_manifest_$i.tsv" >/dev/null || return 1
    sed -e "s/__MODEL__/$MODEL/g" \
        -e "s/__DIT_ENV__/$DIT_ENV/g" \
        -e "s/__PREFILL_ENV__/$PREFILL_ENV/g" \
        -e "s/__TIMESTEPS__/$TIMESTEPS/g" \
        -e "s|eval_manifest.tsv|eval_manifest_$i.tsv|" \
        -e "s|\$EV/out/|\$EV/out_$i/|" \
        -e "s|ALL_DONE|ALL_DONE_$i|" \
        "$SCRIPT_DIR/run_device.sh.tmpl" > "/tmp/run_eval_$i.gen.sh"
    adb push "/tmp/run_eval_$i.gen.sh" "$DEV_EVAL/run_eval_$i.sh" >/dev/null || return 1
  done
  # 确保 root（已 root 则跳过，避免 adb root 重启 adbd 造成后续 adb 瞬时离线）。
  # 放在推送之前，给 adbd 重启留出恢复时间。
  if [ "$(adb shell 'id -u' 2>/dev/null | tr -d '\r')" != "0" ]; then
    adb root >/dev/null || true
    sleep 3
  fi
  adb shell 'for c in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do echo performance > $c; done' || return 1
  # runner 启动前清理旧完成标记（out_*/ALL_DONE_* 已在开头清理）
  for i in $(seq 0 $((RUNNERS - 1))); do
    adb shell "[ -f $DEV_EVAL/run_eval_$i.sh ]" || continue
    adb shell "cd /data/local/tmp/voxcpm-mp && nohup sh eval/run_eval_$i.sh >/dev/null 2>&1 &" </dev/null || return 1
  done
  # 轮询至多 ~60s（nohup 冷启动 + adbd 重启恢复有延迟）。[r] 前缀防 pgrep 匹配父 sh 自身；
  # 用变量承接避免 grep -q 提前关闭管道触发 adb SIGPIPE + pipefail 误判。
  started=""
  for _ in $(seq 1 15); do
    sleep 4
    out=$(adb shell "pgrep -f '[r]un_eval_'" 2>/dev/null) && [ -n "$out" ] && { started=1; break; }
  done
  [ -n "$started" ] && echo "[$lang] runner 已启动" || { echo "[$lang] runner 启动失败（设备端进程可能仍在跑，重跑本脚本可续等）"; return 1; }
}

# 与 device_eval.sh 默认一致，供 parallel_fresh_start 内 sed 使用
DIT_QC=${DIT_QC:-cpu_q4}
DIT_QC_SCOPE=${DIT_QC_SCOPE:-mlp}
DIT_QC_LAYERS=${DIT_QC_LAYERS-}
PREFILL_QC=${PREFILL_QC:-cpu_q8}
TIMESTEPS=${TIMESTEPS:-10}
DIT_ENV=${DIT_QC:+VOXCPM_DIT_QC=$DIT_QC}${DIT_QC_SCOPE:+ VOXCPM_DIT_QC_SCOPE=$DIT_QC_SCOPE}${DIT_QC_LAYERS:+ VOXCPM_DIT_QC_LAYERS=$DIT_QC_LAYERS}
PREFILL_ENV=${PREFILL_QC:+VOXCPM_PREFILL_QC=$PREFILL_QC}

echo "=== 全量评测 | MODEL=$MODEL | 子集=[$EVAL_LANGS] | RUNNERS=$RUNNERS | 结果根=$RESULTS_ROOT"

for lang in $EVAL_LANGS; do
  echo ""
  echo "################ [$lang] 设备端生成 ################"
  export EVAL_LANG=$lang MODEL RESULTS_ROOT

  # 评分已完成（score_rc.txt 有 rc=0 记录）则整体跳过该子集
  if grep -q "^score $lang rc=0$" "$LOG_DIR/score_rc.txt" 2>/dev/null; then
    echo "[$lang] 评分已完成，跳过"
    continue
  fi

  total=$(wc -l < "$MANIFEST_TSV/$lang.tsv")
  n_local=$(ls "$RESULTS_ROOT/zero_shot/$lang/wavs" 2>/dev/null | wc -l)
  dev_md5=$(adb shell "md5sum $DEV_EVAL/eval_manifest.tsv 2>/dev/null" 2>/dev/null | awk '{print $1}' | tr -d '\r')
  local_md5=$(md5sum "$MANIFEST_TSV/$lang.tsv" | awk '{print $1}')
  all_done_remote=""
  out=$(adb shell "[ -f $DEV_EVAL/ALL_DONE ] && echo yes" 2>/dev/null) && [ -n "$out" ] && all_done_remote=1
  running=""
  out=$(adb shell "pgrep -f '[r]un_eval.sh'" 2>/dev/null) && [ -n "$out" ] && running=1
  done_ct=$(adb shell "ls -d $DEV_EVAL/ALL_DONE_* 2>/dev/null | wc -l" 2>/dev/null | tr -d '\r')
  para_residue=""
  out=$(adb shell "ls -d $DEV_EVAL/out_* $DEV_EVAL/ALL_DONE_* 2>/dev/null" 2>/dev/null) && [ -n "$out" ] && para_residue=1

  if [ "$n_local" -ge "$total" ]; then
    echo "[$lang] 本地已有 $n_local/$total wavs，跳过设备端生成"
  elif [ "$RUNNERS" -le 1 ] && [ -n "$all_done_remote" ] && [ "$dev_md5" = "$local_md5" ]; then
    echo "[$lang] 设备端已全部完成，直接拉回"
  elif [ "$RUNNERS" -gt 1 ] && [ "${done_ct:-0}" -ge "$RUNNERS" ]; then
    echo "[$lang] 设备端并行任务已全部完成，直接拉回"
  else
    # 未确认完成 → 需要确保在跑并监控
    if [ "$RUNNERS" -le 1 ] && [ "$dev_md5" = "$local_md5" ] && [ -n "$running" ]; then
      echo "[$lang] 检测到设备端正在续跑本子集，跳过 push/start"
    elif [ "$RUNNERS" -gt 1 ] && [ -n "$para_residue" ]; then
      echo "[$lang] 检测到设备端并行任务残留，续等"
    else
      if [ "$RUNNERS" -gt 1 ]; then
        parallel_fresh_start "$lang" || exit 1
      else
        # 切换子集必须 FRESH=1：设备端 out/ 是单一目录，uttid 跨子集同名会被续跑误跳过
        FRESH=1 bash "$SCRIPT_DIR/device_eval.sh" push || exit 1
        FRESH=1 bash "$SCRIPT_DIR/device_eval.sh" start || exit 1
      fi
    fi

    t0=$(date +%s); last_n=-1; last_log=0
    while true; do
      sleep 60
      now=$(date +%s)
      if [ "$RUNNERS" -gt 1 ]; then
        done_ct=$(adb shell "ls -d $DEV_EVAL/ALL_DONE_* 2>/dev/null | wc -l" 2>/dev/null | tr -d '\r')
        n=$(adb shell "ls $DEV_EVAL/out_*/*.wav 2>/dev/null | wc -l" 2>/dev/null | tr -d '\r')
      else
        done_ct=$([ -n "$(adb shell "[ -f $DEV_EVAL/ALL_DONE ] && echo yes" 2>/dev/null | grep yes)" ] && echo 1 || echo 0)
        n=$(adb shell "ls $DEV_EVAL/out/*.wav 2>/dev/null | wc -l" 2>/dev/null | tr -d '\r')
      fi
      if [ "${done_ct:-0}" -ge "$RUNNERS" ]; then
        echo "[$lang] 设备端完成，用时 $(( (now - t0) / 60 )) min"
        break
      fi
      # 每 20 条或每 10 分钟打一次进度
      if [ $(( n - last_n )) -ge 20 ] || [ $(( now - last_log )) -ge 600 ]; then
        echo "[$lang] $(date '+%H:%M:%S') $n / $total"
        last_n=$n; last_log=$now
      fi
      # runner 全部死亡且未完成 → 早退（避免空等到超时）。
      # adb 本身失败时不断言死亡（条件为假），下一轮重试。
      if out=$(adb shell "pgrep -f '[r]un_eval'" 2>/dev/null) && [ -z "$out" ]; then
        echo "[$lang] runner 已全部退出但未完成（$n / $total），设备日志尾部："
        adb shell "tail -5 $DEV_EVAL/eval.log" 2>/dev/null
        exit 1
      fi
      # 硬超时 8h，避免无限等待
      if [ $(( now - t0 )) -gt 28800 ]; then
        echo "[$lang] 设备端超时（>8h，停在 $n / $total）"
        exit 1
      fi
    done
  fi

  # 拉回（并行：合并 out_*；串行：device_eval.sh pull）
  mkdir -p "$RESULTS_ROOT/zero_shot/$lang/wavs"
  if [ "$RUNNERS" -gt 1 ]; then
    adb shell "ls $DEV_EVAL/out_*/*.wav 2>/dev/null" 2>/dev/null | tr -d '\r' | while read -r f; do
      base=$(basename "$f")
      [ -f "$RESULTS_ROOT/zero_shot/$lang/wavs/$base" ] || adb pull "$f" "$RESULTS_ROOT/zero_shot/$lang/wavs/$base" >/dev/null
    done
    adb shell "rm -rf $DEV_EVAL/out_* $DEV_EVAL/ALL_DONE_* $DEV_EVAL/eval_manifest_*.tsv $DEV_EVAL/run_eval_*.sh" >/dev/null 2>&1 || true
  else
    bash "$SCRIPT_DIR/device_eval.sh" pull || exit 1
    # 防止 ALL_DONE 残留被下一子集误判为「已完成」
    adb shell "rm -f $DEV_EVAL/ALL_DONE" >/dev/null 2>&1 || true
  fi
  n_local=$(ls "$RESULTS_ROOT/zero_shot/$lang/wavs" | wc -l)
  echo "[$lang] 拉回 $n_local / $total wavs"
  [ "$n_local" -lt "$total" ] && { echo "[$lang] 缺句，评分会按实际条数走"; }

  # 评分后台跑：设备继续跑下一个子集；GPU 与板子互不冲突
  ( bash "$EVAL_DIR/eval_all.sh" --decode-root "$RESULTS_ROOT/zero_shot" --langs "$lang" \
      --asr-njobs "$ASR_NJOBS" > "$LOG_DIR/score_$lang.log" 2>&1
    echo "score $lang rc=$?" >> "$LOG_DIR/score_rc.txt" ) &
  echo "[$lang] 评分已后台启动 → $LOG_DIR/score_$lang.log"
done

echo ""
echo "=== 等待全部评分完成 ==="
wait
bad=$(grep -v 'rc=0' "$LOG_DIR/score_rc.txt" 2>/dev/null | wc -l)
if [ "$bad" -ne 0 ]; then
  echo "有 $bad 个子集评分失败，见 $LOG_DIR/score_*.log"
  cat "$LOG_DIR/score_rc.txt"
  exit 1
fi

echo ""
echo "========== 汇总 (MODEL=$MODEL) =========="
printf "%-10s %-12s %-12s %-10s\n" "lang" "WER/CER(%)" "SIM(x100)" "DNSMOS"
for lang in $EVAL_LANGS; do
  d="$RESULTS_ROOT/zero_shot/$lang"
  wer=$(grep -oP 'WER: \K[0-9.]+' "$d/wav_res_ref_text.wer" 2>/dev/null || echo "-")
  sim=$(awk '/^avg/{print $3}' "$d/spk_simi_scores.txt" 2>/dev/null || echo "-")
  mos=$(cat "$d/dnsmos_mean.txt" 2>/dev/null || echo "-")
  printf "%-10s %-12s %-12s %-10s\n" "$lang" "$wer" "$sim" "$mos"
done
bash "$SCRIPT_DIR/device_eval.sh" stop
