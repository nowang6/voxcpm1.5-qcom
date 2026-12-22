#!/usr/bin/env bash
# shellcheck disable=SC2154 # 共享变量由 load_profile 和 device.sh 设置
# 在独立的 QCS8550 部署目录内运行。参数为动作、轮数、组名列表。
set -euo pipefail
cd "$(dirname "$0")/.."
exec 9>"$HOME/.voxcpm-qcs8550.lock"
flock 9
mkdir -p ../results
trap 'echo FAILED >../results/status' EXIT
echo RUNNING >../results/status
: >../results/acceptance.txt
source scripts/profile.sh
source scripts/lib/device.sh
source scripts/lib/acceptance.sh
source scripts/lib/metrics.sh
action=${1:?缺少动作}
rounds=${2:?缺少轮数}
shift 2
case "$action" in
  run) [[ $# == 1 ]] || exit 2 ;;
  verify) [[ $# -gt 0 ]] || exit 2 ;;
  bench) [[ $# -gt 0 && $rounds =~ ^[1-9][0-9]*$ ]] && ((rounds % 2)) || exit 2 ;;
  *) exit 2 ;;
esac
select_profiles "$@"
reference=R0
# 部署候选没有 R0 对照，自身即数值基准。
[[ $full_acceptance == 1 ]] || reference=$group
# 每次从数值对照开始，用户选择的顺序只影响计时。
checks=("$reference")
for name in "${profiles[@]}"; do
  if [[ $name != "$reference" ]]; then checks+=("$name"); fi
done
echo "QCS8550 cpu 5-7 threads=3 seed=42 steps=10 tempo=0.85 $action rounds=$rounds ${profiles[*]}" >../results/run.txt
printf '%s\n' "$short" >../results/short.txt
printf '%s\n' "$long" >../results/long.txt
profile_table "${checks[@]}" >../results/profiles.tsv
verify_profiles "${checks[@]}"
if [[ $action == verify ]]; then
  verification_manifest ../results "${checks[@]}" >../results/evidence.sha256
fi
cat ../results/acceptance.txt
case "$action" in
  run)
    load_profile "${profiles[0]}"
    if [[ -f ../assets/text.txt ]]; then short=$(cat ../assets/text.txt); fi
    printf '%s\n' "$short" >"$dir/output.txt"
    synthesize_clone "$short" output
    grep -F 'stop=1' "$dir/output.log"
    awk -v shapes="$dit_shapes" -f scripts/p0_split.awk "$dir/output.log" >"$dir/output.split"
    ;;
  bench)
    if [[ $reference != R0 ]]; then
      synthesize_clone "$short" short
      synthesize_clone "$long" long
      for sample in short long; do
        grep -F 'stop=1' "$dir/$sample.log"
        awk -v shapes="$dit_shapes" -f scripts/p0_split.awk "$dir/$sample.log" >"$dir/$sample.split"
      done
    fi
    benchmark_profiles "${profiles[@]}"
    summarize_results ../results "$rounds" "${profiles[@]}"
    ;;
esac
echo PASS >../results/status
trap - EXIT
