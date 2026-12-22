#!/usr/bin/env bash
# shellcheck disable=SC2154 # 共享变量由 load_profile 和 device.sh 设置
set -euo pipefail

cpu_temperature() {
  local z type temp max=
  for z in "$1"/thermal_zone*; do
    [[ -r $z/type ]] || continue
    read -r type <"$z/type" || continue
    case "$type" in cpu-*|cpuss-*) ;; *) continue ;; esac
    read -r temp <"$z/temp" && [[ $temp =~ ^-?[0-9]+$ ]] || {
      echo "无法读取 CPU 温度 $z/temp" >&2
      return 1
    }
    if [[ -z $max ]] || ((temp > max)); then max=$temp; fi
  done
  [[ -n $max ]] || { echo "$1 中没有可用的 cpu-* 或 cpuss-* 热区" >&2; return 1; }
  echo "$max"
}

benchmark_profiles() {
  local g sample stem r i cpu temperature
  local -a selected=("$@")
  for cpu in 5 6 7; do
    test "$(cat "/sys/devices/system/cpu/cpu$cpu/cpufreq/scaling_governor")" = performance
  done
  for g in "${selected[@]}"; do
    load_profile "$g"
    VOXCPM_PROFILE_OPS=1 VOXCPM_PROFILE_OPS_CSV="$dir/profile.csv" synthesize_clone "$short" profile
  done
  unset VOXCPM_PROFILE_OPS VOXCPM_PROFILE_OPS_CSV VOXCPM_PIPELINE_TRACE VOXCPM_DIT_THREAD_TRACE_CSV
  sleep 20
  for ((r=1; r<=rounds; r++)); do
    for ((i=0; i<${#selected[@]}; i++)); do
      load_profile "${selected[(i+r-1)%${#selected[@]}]}"
      for sample in short long; do
        stem="$sample-r$r"
        sleep 3
        temperature=$(cpu_temperature /sys/class/thermal)
        echo "$temperature" >"$dir/$stem.temp"
        cat /sys/devices/system/cpu/cpu{5,6,7}/cpufreq/scaling_cur_freq >"$dir/$stem.freq"
        echo "${dir##*/} $stem $(date)"
        synthesize_clone "${!sample}" "$stem"
        grep -F 'stop=1' "$dir/$stem.log"
        case "$sample" in
          short) check_paths "$dir/$stem.log" 58 ;;
          long) check_paths "$dir/$stem.log" 102 ;;
        esac
        if ! awk -v shapes="$dit_shapes" -f scripts/p0_split.awk "$dir/$stem.log" >"$dir/$stem.split"; then
          awk -f scripts/rtf.awk "$dir/$stem.log" >"$dir/$stem.excluded"
          echo "${dir##*/} $stem 行分配未通过，单列于 $dir/$stem.excluded，请检查 $dir/$stem.split 并重测" >&2
          exit 1
        fi
        awk -f scripts/rtf.awk "$dir/$stem.log"
        cmp "../results/$reference/$sample.wav" "$dir/$stem.wav"
      done
    done
  done
}

summarize_results() {
  local root=$1 rounds=$2 g sample r median
  shift 2
  printf 'profile\tsample\tround\tprefill_ms\tdecode_ms\ttotal_ms\toutput_s\tRTF\n' >"$root/summary.tsv"
  for g in "$@"; do
    for sample in short long; do
      for ((r=1; r<=rounds; r++)); do
        awk -f scripts/rtf.awk "$root/$g/$sample-r$r.log" | sed "s/^/r$r /; s/$/ split=$sample-r$r.split/"
      done | LC_ALL=C sort -t= -k6,6n >"$root/$g/$sample-rtf.txt"
      median=$(sed -n "$(((rounds+1)/2))p" "$root/$g/$sample-rtf.txt")
      echo "$g $sample $median"
      awk -v g="$g" -v s="$sample" 'BEGIN{OFS="\t"}
        {for(i=2;i<=6;i++){sub(/^[^=]+=/,"",$i); sub(/m?s$/,"",$i)}
         print g,s,$1,$2,$3,$4,$5,$6}' <<<"$median" >>"$root/summary.tsv"
    done
  done
}
