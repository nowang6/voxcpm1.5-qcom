#!/usr/bin/env bash
# shellcheck disable=SC2154,SC2034 # 从 load_profile 读取模型和结果路径，向验收、测速提供固定输入
set -euo pipefail
b=./build-qcs8550
export LD_LIBRARY_PATH="$PWD/build-qcs8550/ggml/src" OMP_NUM_THREADS=3
short='你好，欢迎体验 VoxCPM 语音合成模型。'
long='你好，欢迎体验端侧语音合成。今天我们一起了解声音是怎样产生的。物体振动时，会带动周围的空气振动，声音就这样传到了我们的耳朵里。'
synthesize_clone() {
  OMP_NUM_THREADS=3 taskset -c 5-7 ./build-qcs8550/examples/tts-bin --backend cpu --threads 3 \
    --model "$model" --tokenizer ../models/voxcpm-tokenizer.gguf \
    --prompt-feat ../assets/out/zero_shot_prompt_feat.npz --prompt-text "$(cat ../assets/zero_shot_prompt.txt)" \
    --text "$1" --seed 42 --timesteps 10 --enable-time-stretch --tempo 0.85 \
    "${@:3}" --out "$dir/$2.wav" >"$dir/$2.log" 2>&1
}
