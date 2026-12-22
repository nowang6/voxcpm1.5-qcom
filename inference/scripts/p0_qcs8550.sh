#!/usr/bin/env bash
# 在独立部署目录的 inference/ 下运行。模型、参考、构建路径见 README。
set -euo pipefail
b=./build-qcs8550
model=../models/voxcpm1.5-0.5b-distill-qat-P-smoke-fsq_lm10-f16-q4_0.gguf
export LD_LIBRARY_PATH="$PWD/build-qcs8550/ggml/src" OMP_NUM_THREADS=3
export VOXCPM_LM_QC=off VOXCPM_DIT_QC=cpu_q4 VOXCPM_DIT_QC_SCOPE=mlp
export VOXCPM_DIT_MATMUL9=all VOXCPM_DIT_ROW_SPLIT=auto
unset VOXCPM_DIT_FMLAL VOXCPM_DIT_QC_LAYERS VOXCPM_DIT_TRUNC_STEPS
unset VOXCPM_PREFILL_QC_SCOPE VOXCPM_PREFILL_QC_LAYERS VOXCPM_PROFILE_OPS
unset VOXCPM_PROFILE_OPS_CSV VOXCPM_PIPELINE_TRACE VOXCPM_DIT_STEP_DUMP
unset VOXCPM_SNAKE_LUT VOXCPM_SNAKE_FUSED VOXCPM_DW_F32 VOXCPM_DIT_THREAD_TRACE_CSV
configure_p0() {
  group=$1
  case "$group" in R0|A1|A2|A3|A4|B1|B2|B3|B12|B4|AB) ;; *) return 2 ;; esac
  dir="../results/$group"
  mkdir -p "$dir"
  export VOXCPM_PREFILL_QC=off VOXCPM_PREFILL_FMLAL=off VOXCPM_PREFILL_AUDIO_ONLY=off
  export VOXCPM_VAE_REPACK=off VOXCPM_VAE_STREAM_DW=off VOXCPM_VAE_FUSE=off
  case "$group" in A1|A4|AB) export VOXCPM_PREFILL_QC=repack_only ;; esac
  case "$group" in A2|A4|AB) export VOXCPM_PREFILL_FMLAL=on ;; esac
  case "$group" in A3|A4|AB) export VOXCPM_PREFILL_AUDIO_ONLY=on ;; esac
  case "$group" in
    B1) export VOXCPM_VAE_REPACK=q8 ;;
    B2) export VOXCPM_VAE_REPACK=q4 ;;
    B12|B4|AB) export VOXCPM_VAE_REPACK=all ;;
  esac
  case "$group" in B3|B4|AB) export VOXCPM_VAE_STREAM_DW=on ;; esac
  case "$group" in B4|AB) export VOXCPM_VAE_FUSE=on ;; *) export VOXCPM_VAE_FUSE=off ;; esac
}
short='你好，欢迎体验 VoxCPM 语音合成模型。'
long='你好，欢迎体验端侧语音合成。今天我们一起了解声音是怎样产生的。物体振动时，会带动周围的空气振动，声音就这样传到了我们的耳朵里。'
synthesize_p0() {
  OMP_NUM_THREADS=3 taskset -c 5-7 ./build-qcs8550/examples/tts-bin --backend cpu --threads 3 \
    --model "$model" --tokenizer ../models/voxcpm-tokenizer.gguf \
    --prompt-feat ../assets/out/zero_shot_prompt_feat.npz --prompt-text "$(cat ../assets/zero_shot_prompt.txt)" \
    --text "$1" --seed 42 --timesteps 10 --enable-time-stretch --tempo 0.85 \
    "${@:3}" --out "$dir/$2.wav" >"$dir/$2.log" 2>&1
}

validate_p0() {
  configure_p0 "$1"
  env | grep '^VOXCPM_' | sort >"$dir/config.txt"
  VOXCPM_PREFILL_DUMP="$dir/dump" OMP_NUM_THREADS=3 taskset -c 5-7 ./build-qcs8550/examples/voxcpm-prefill-forward \
    --threads 3 --model "$model" --mock-dir ../assets/mock --qc "$VOXCPM_PREFILL_QC" \
    >"$dir/l2.log" 2>&1
  test -s "$dir/dump"
  cmp ../results/R0/dump "$dir/dump"
  VOXCPM_PIPELINE_TRACE="$dir/l4.csv" OMP_NUM_THREADS=3 taskset -c 5-7 \
    ./build-qcs8550/examples/tts-bin --backend cpu --threads 3 --timesteps 10 --model "$model" \
    --prompt-feat ../assets/mock/prefill.npz --manifest ../assets/mock/manifest.json \
    --x0-dir ../assets/mock/captures --reference ../assets/mock/reference.wav \
    --out "$dir/l4.wav" >"$dir/l4.log" 2>&1
  grep -F 'prefix_cond ==' "$dir/l4.log"
  grep -F 'stop=1' "$dir/l4.log"
  awk -F'mu cos=' '/frame0: mu cos=/{ok=($2+0>=0.999); print} END{exit !ok}' "$dir/l4.log"
  grep -F 'q4_copy=0 q8_copy=21 q8_to_q4=0 f16_to_q4=0 f16_to_q8=0' "$dir/l4.log"
  grep -F 'FMLAL=1 F16x9' "$dir/l4.log"
  grep -F 'I8MM=1 Q8_0x9' "$dir/l4.log"
  taskset -c 5-7 "$b/examples/voxcpm-dit-replay" "$model" ../assets/smoke.npz "$dir/open.f32" \
    >"$dir/open.csv" 2>"$dir/open.log"
  VOXCPM_PIPELINE_TRACE="$dir/short.csv" synthesize_p0 "$short" short
  synthesize_p0 "$short" parallel --parallel-vae
  grep -F "stop=1" "$dir/parallel.log"
  cmp ../results/R0/parallel.wav "$dir/parallel.wav"
  # Linux CLI 的 parallel-vae 默认不借用 AR 池，用集成测试接口覆盖预热与尾块切换。
  PCM_TEST_AR_THREADS=3 PCM_TEST_AR_CPU_MASK=0xe0 PCM_TEST_VAE_WARMUP_AR_TEAM=1 \
    OMP_NUM_THREADS=3 taskset -c 5-7 "$b/examples/pcm-sink-test" --backend cpu --threads 3 --parallel-vae \
    --model "$model" --tokenizer ../models/voxcpm-tokenizer.gguf \
    --prompt-feat ../assets/out/zero_shot_prompt_feat.npz --prompt-text "$(cat ../assets/zero_shot_prompt.txt)" \
    --text "$short" --seed 42 --timesteps 10 --enable-time-stretch --tempo 0.85 \
    --out "$dir/team.wav" >"$dir/team.log" 2>&1
  grep -F "[warmup-team] begin threads=3" "$dir/team.log"
  grep -F "[tail-team] decode threads=3" "$dir/team.log"
  cmp ../results/R0/team.wav "$dir/team.wav"
  VOXCPM_PIPELINE_TRACE="$dir/long.csv" synthesize_p0 "$long" long
  for sample in l4 short long; do
    grep -F "stop=1" "$dir/$sample.log"
    test -s "$dir/$sample.csv.frames.csv"
    cut -d, -f1,2 "$dir/$sample.csv.frames.csv" >"$dir/$sample.hashes"
    count=$(sed -n 's/.*帧数=\([0-9]*\) stop=1.*/\1/p' "$dir/$sample.log")
    test "$(wc -l <"$dir/$sample.hashes")" -eq "$((count+1))"
    cmp "../results/R0/$sample.hashes" "$dir/$sample.hashes"
    cmp "../results/R0/$sample.wav" "$dir/$sample.wav"
  done
  cmp ../results/R0/open.csv "$dir/open.csv"
  cmp ../results/R0/open.f32 "$dir/open.f32"
  awk -F, -v n="$frames" 'NR==1 {next}
      $1!=NR-2 || tolower($0) ~ /nan|inf/ {exit 1}
      END {if (NR!=n+1) exit 1}' "$dir/open.csv"
  test "$(stat -c %s "$dir/open.f32")" -eq "$((frames*64*4*4))"
  od -An -v -tf4 "$dir/open.f32" | awk 'tolower($0) ~ /nan|inf/ {bad=1} END {exit bad}'
  check_paths_p0 "$dir/short.log" 58
  check_paths_p0 "$dir/long.log" 102
}

check_paths_p0() {
  local log=$1 tokens=$2 columns
  columns=$((tokens * 5))
  case "$group" in A4|AB) columns=110 ;; esac
  case "$group" in
    A1|A4|AB)
      grep -E 'request=repack_only .*q8_copy=[1-9][0-9]* q8_to_q4=0 f16_to_q4=0 f16_to_q8=0' "$log"
      grep -F 'prefill 影子已释放' "$log"
      grep -Fx "[FeatEnc] columns=$columns repack_only=paired down=fallback-reduction" "$log"
      for lm in BaseLM ResLM; do
        grep -Fx "[$lm] T=$tokens fallback-reduction bytes=0 conversions=0" "$log"
      done ;;
  esac
  case "$group" in A2|A4|AB) grep -F 'prefill_fmlal 1024x4096=20 1024x1024=20 1024x128=20 4096x1024=10 casts=40' "$log" ;; esac
  case "$group" in A3|A4|AB) grep -F 'encoded=22 columns=110' "$log" ;; esac
  case "$group" in B1|B12|B4|AB)
    grep -F 'q8=5' "$log"
    test "$(grep -c 'vae_q8_sdot K=' "$log")" -eq 10 ;;
  esac
  case "$group" in B2|B12|B4|AB)
    grep -F 'q4=16' "$log"
    # 预热和稳态各 16 个实际命中。派生成功后仍可能因归约不兼容而回退。
    test "$(grep -c '^\[VAE\] pointwise .* REPACK$' "$log")" -eq 32
    test "$(grep -c '^\[VAE\] pointwise ' "$log")" -eq 32 ;;
  esac
  case "$group" in B3|B4|AB) grep -F 'stream_dw=15 sites=21' "$log" ;; esac
  case "$group" in B4|AB) grep -F "fuse residual=15 overlap=5" "$log" ;; esac
}

mkdir -p ../results
frames=$(awk -F'[:,]' '/"num_frames"/{print $2+0;exit}' ../assets/mock/manifest.json)
test "$frames" -gt 0
sha256sum "$model" "$b"/examples/{tts-bin,voxcpm-prefill-forward,voxcpm-dit-replay} \
  "$b"/ggml/src/libggml*.so.0 ../assets/smoke.npz ../assets/mock/manifest.json >../results/checksums
for test_name in prefill-audio-only repack-only prefill-matmul vae-repack; do
  taskset -c 5-7 "$b/examples/$test_name-test" full >"../results/$test_name.log" 2>&1
done
taskset -c 5-7 "$b/examples/vae-stream-kernel-test" "$model" >../results/vae-stream.log 2>&1
validate_p0 R0
if (($# == 0)); then set -- A4 B4 AB; fi
for candidate in "$@"; do validate_p0 "$candidate"; done
groups_p0=(R0 "$@")
for cpu in 5 6 7; do
  test "$(cat "/sys/devices/system/cpu/cpu$cpu/cpufreq/scaling_governor")" = performance
done
for g in "${groups_p0[@]}"; do
  configure_p0 "$g"
  VOXCPM_PROFILE_OPS=1 VOXCPM_PROFILE_OPS_CSV="$dir/profile.csv" synthesize_p0 "$short" profile
done
unset VOXCPM_PROFILE_OPS VOXCPM_PROFILE_OPS_CSV VOXCPM_PIPELINE_TRACE VOXCPM_DIT_THREAD_TRACE_CSV
sleep 20
for r in 1 2 3 4 5; do
  for ((i=0; i<${#groups_p0[@]}; i++)); do
    configure_p0 "${groups_p0[(i+r-1)%${#groups_p0[@]}]}"
    for sample in short long; do
      stem="$sample-r$r"
      sleep 3
      for z in /sys/class/thermal/thermal_zone*; do
        case "$(cat "$z/type")" in cpu-*|cpuss-*) cat "$z/temp" ;; esac
      done | sort -n | tail -1 >"$dir/$stem.temp"
      cat /sys/devices/system/cpu/cpu{5,6,7}/cpufreq/scaling_cur_freq >"$dir/$stem.freq"
      echo "$group $stem $(date)"
      synthesize_p0 "${!sample}" "$stem"
      case "$sample" in
        short) check_paths_p0 "$dir/$stem.log" 58 ;;
        long) check_paths_p0 "$dir/$stem.log" 102 ;;
      esac
      if ! awk -f scripts/p0_split.awk "$dir/$stem.log" >"$dir/$stem.split"; then
        awk -f scripts/rtf.awk "$dir/$stem.log" >"$dir/$stem.excluded"
        echo "$group $stem 行分配未通过，单列于 $dir/$stem.excluded，请检查 $dir/$stem.split 并重测" >&2
        exit 1
      fi
      awk -f scripts/rtf.awk "$dir/$stem.log"
      cmp "../results/R0/$sample.wav" "$dir/$stem.wav"
    done
  done
done
for g in "${groups_p0[@]}"; do
  for sample in short long; do
    for r in 1 2 3 4 5; do
      awk -f scripts/rtf.awk "../results/$g/$sample-r$r.log" | sed "s/^/r$r /; s/$/ split=$sample-r$r.split/"
    done | sort -t= -k6,6n >"../results/$g/$sample-rtf.txt"
    printf '%s %s ' "$g" "$sample"
    sed -n '3p' "../results/$g/$sample-rtf.txt"
  done
done
