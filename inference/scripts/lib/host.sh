#!/usr/bin/env bash
# shellcheck disable=SC2154 # 共享变量由 load_profile 和 device.sh 设置
set -euo pipefail

parse_request() {
  local requested=deploy
  local -a names
  action=$1
  shift
  rounds=5
  reuse=
  text=
  if [[ $action == bench ]]; then requested=baseline,fast; fi
  while (($#)); do
    case "$action:$1" in
      *:--help|*:-h)
        echo 'bash scripts/run.sh [--profile deploy] [--text 文本]'
        echo 'bash scripts/verify.sh [--profile deploy | --profiles baseline,fast]'
        echo 'bash scripts/bench.sh [--profiles baseline,fast] [--rounds 5] [--reuse profiles-XXXXXXXX]'
        echo 'bash scripts/profile.sh --list'
        exit 0 ;;
      bench:--reuse) reuse=${2:?缺少已通过的 verify 目录名}
        [[ $reuse =~ ^profiles-[a-zA-Z0-9]{8}$ ]] || return 2 ;;
      run:--profile|verify:--profile) requested=${2:?缺少预设}; [[ $requested != *,* ]] || return 2 ;;
      verify:--profiles|bench:--profiles) requested=${2:?缺少预设} ;;
      bench:--rounds) rounds=${2:?缺少轮数} ;;
      run:--text) text=${2:?缺少文本} ;;
      *) echo "不支持 $action $1" >&2; return 2 ;;
    esac
    shift 2
  done
  [[ $rounds =~ ^[1-9][0-9]*$ ]] && ((rounds % 2)) || { echo '轮数须为正奇数' >&2; return 2; }
  [[ $requested =~ ^[A-Za-z0-9-]+(,[A-Za-z0-9-]+)*$ ]] || { echo '预设列表格式错误' >&2; return 2; }
  IFS=, read -ra names <<<"$requested"
  [[ $action != run || ${#names[@]} == 1 ]] || { echo '请指定一个预设' >&2; return 2; }
  select_profiles "${names[@]}"
}

deploy_and_run() {
  local remote out expected actual rc=0
  local -a binaries
  profile_binaries
  expected=off
  if [[ $group != deploy ]]; then
    expected=dit-only
    test -s ../assets/out/p0/smoke.npz || { echo '缺少同源参考 assets/out/p0/smoke.npz' >&2; return 1; }
  fi
  actual=$(cd ../model-export && source .venv/bin/activate && python ../inference/scripts/qc_model.py "$model")
  [[ $actual == "$expected" ]] || { echo "GGUF 策略异常 $actual" >&2; return 1; }
  remote=$(ssh qu 'mkdir -p code/voxcpm1.5-qcom && mktemp -d code/voxcpm1.5-qcom/profiles-XXXXXXXX')
  [[ $remote =~ ^code/voxcpm1\.5-qcom/profiles-[a-zA-Z0-9]+$ ]] || return 1
  out="../assets/out/${remote##*/}"
  mkdir -p "$out"
  echo "主机 $out　板端 qu:$remote"
  (
    cd ..
    # 只链接已完成部署的文件。新目录为空，禁止原地修改共享文件。
    local previous
    previous=$(ssh qu "cd code/voxcpm1.5-qcom && for f in profiles-????????/results/status; do
      if test -f \"\$f\" && grep -qx PASS \"\$f\" && test -f \"\${f%/results/status}/${model#../}\"; then
        stat -c '%Y %n' \"\$f\"
      fi
    done | sort -rn | sed -n '1s|^[0-9]* \\(profiles-[a-zA-Z0-9]*\\)/results/status$|\\1|p'")
    local -a links=(--link-dest=..)
    if [[ $previous =~ ^profiles-[a-zA-Z0-9]{8}$ ]]; then links+=("--link-dest=../$previous"); fi
    rsync -acR "${links[@]}" "${model#../}" models/voxcpm-tokenizer.gguf config/model-defaults.env assets/mock assets/out/zero_shot_prompt_feat.npz \
      assets/zero_shot_prompt.txt "${binaries[@]/#/inference/build-qcs8550/examples/}" \
      inference/build-qcs8550/ggml/src/libggml*.so* \
      inference/scripts/{profile.sh,board.sh,p0_qcs8550.sh,lib,rtf.awk,p0_split.awk} "qu:$remote/"
  )
  if [[ $group != deploy ]]; then rsync -a ../assets/out/p0/smoke.npz "qu:$remote/assets/"; fi
  if [[ -n ${text:-} ]]; then printf '%s' "$text" | ssh qu "cat >'$remote/assets/text.txt'"; fi
  ssh qu "cd '$remote/inference' && REUSE_VERIFY='$reuse' bash scripts/board.sh $action $rounds ${profiles[*]}" \
    2>&1 | tee "$out/run.log" || rc=$?
  rsync -a "qu:$remote/results/" "$out/"
  echo "结果 $out"
  [[ $rc == 0 && $(cat "$out/status") == PASS ]]
}
