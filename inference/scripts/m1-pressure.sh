#!/usr/bin/env bash
# 在已验收的设备构建上运行，使用与 m1-workload 相同的路径和环境。
set -euo pipefail
: "${platform:?}" "${inputs:?}" "${model:?}" "${tok:?}" "${bin:?}" "${out:?}"
mkdir "$out"
set -- "$bin/pcm-sink-test" --backend cpu --threads 3 --model "$model" --tokenizer "$tok" \
    --seed 42 --cfg 2.0 --timesteps 10 --enable-time-stretch --tempo 0.85 \
    --prompt-feat "$inputs/zero_shot_prompt_feat.npz" --prompt-text "$(cat "$inputs/zero_shot_prompt.txt")" \
    --text '你好，欢迎体验 VoxCPM 语音合成模型。' --min-len 7 --max-frames 7 --pcm-f32 /dev/null
case "$platform" in
    qcs8550) set -- taskset -c 5-7 "$@" ;;
    sm6650) set -- taskset e0 "$@" ;;
    *) exit 2 ;;
esac
export OMP_NUM_THREADS=3
"$@" --serial-vae >"$out/ref.log" 2>&1
export PCM_TEST_SLEEP_MS=3000 PCM_TEST_QUEUE_CAPACITY=1
export PCM_TEST_AR_CPU_MASK=0xe0 PCM_TEST_AR_THREADS=3 PCM_TEST_VAE_WARMUP_AR_TEAM=1
VOXCPM_PIPELINE_TRACE="$out/slow.csv" "$@" --parallel-vae >"$out/slow.log" 2>&1
grep -F '[warmup-team] begin threads=3' "$out/slow.log"
grep -F '[tail-team] decode threads=3' "$out/slow.log"
grep -F 'queue_capacity=1 queue_peak=1' "$out/slow.log"
grep '^PASS: sink' "$out/ref.log" >"$out/ref"
grep '^PASS: sink' "$out/slow.log" | cmp "$out/ref" -
PCM_TEST_CANCEL=1 "$@" --parallel-vae >"$out/cancel.log" 2>&1
grep -F 'PCM 消费者取消' "$out/cancel.log"
