#!/usr/bin/env bash
# 在设备的 inference 目录运行。Android 由 mksh 执行。
set -euo pipefail
: "${platform:?}" "${tok:?}" "${action:?}" "${bin:?}" "${model:?}" "${out:?}" "${inputs:?}"
export OMP_NUM_THREADS=3
run_cpu() {
    if [ "$platform" = qcs8550 ]; then
        taskset -c 5-7 "$@"
    else
        taskset e0 "$@"
    fi
}
mkdir "$out"
case "$action" in
pairs)
    while IFS="$(printf '\t')" read -r lang id seed digest prompt text; do
        key=$lang-$id
        feat=$inputs/$key.npz
        echo "$digest  $feat" | sha256sum -c -
        VOXCPM_PIPELINE_TRACE="$out/$key.csv" run_cpu "$bin/tts-bin" --model "$model" --tokenizer "$tok" \
            --backend cpu --threads 3 --seed "$seed" --timesteps 10 --cfg 2.0 --disable-time-stretch \
            --prompt-feat "$feat" --prompt-text "$prompt" --text "$text" --out "$out/$key.wav" >"$out/$key.log" 2>&1
    done <"$inputs/pairs.tsv"
    ;;
stress)
    set -- "$bin/pcm-sink-test" --model "$model" --tokenizer "$tok" --backend cpu --threads 3 \
        --seed 42 --timesteps 10 --cfg 2.0 --prompt-feat "$inputs/zero_shot_prompt_feat.npz" \
        --prompt-text "$(cat "$inputs/zero_shot_prompt.txt")" --text '你好，欢迎体验 VoxCPM 语音合成模型。' --pcm-f32 /dev/null
    run_cpu "$@" --serial-vae --min-len 7 --max-frames 7 --disable-time-stretch >"$out/ref.log" 2>&1
    PCM_TEST_REPEAT=30 PCM_TEST_RECOVER=1 run_cpu "$@" --parallel-vae --min-len 7 --max-frames 7 \
        --disable-time-stretch >"$out/repeat.log" 2>&1
    grep '^PASS: sink' "$out/ref.log" >"$out/ref"
    grep '^PASS: sink' "$out/repeat.log" | cmp "$out/ref" -
    PCM_TEST_SECONDS=3600 PCM_TEST_ALT_TEXT='你好，欢迎体验端侧语音合成。今天我们一起了解声音是怎样产生的。物体振动时，会带动周围的空气振动，声音就这样传到了我们的耳朵里。' \
        run_cpu "$@" --parallel-vae --enable-time-stretch --tempo 0.85 >"$out/hour.log" 2>&1
    ;;
*) exit 2 ;;
esac
