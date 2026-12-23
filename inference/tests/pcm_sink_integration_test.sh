#!/usr/bin/env bash
# pcm-sink 集成测试：真实 GGUF + 分词器 + 参考音色，核对串行/并行 VAE、回调取消与异常、
# PCM 与 WAV 一致性，以及 max_frames=1/2/3/4/7 的未变速样本总数。
# 由 CTest 在 VOXCPM_BUILD_INTEGRATION_TESTS=ON 时注册；缺资产时列出具体缺项后失败。
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
REPO=$(cd "$ROOT/.." && pwd)
BIN=${PCM_SINK_BIN:-$ROOT/build-host/examples/pcm-sink-test}
source "$REPO/config/model-defaults.env"
MODEL=${PCM_TEST_MODEL:-$REPO/models/$CFG_DEPLOY}
TOKENIZER=${PCM_TEST_TOKENIZER:-$REPO/models/voxcpm-tokenizer.gguf}
PROMPT_FEAT=${PCM_TEST_PROMPT_FEAT:-$REPO/assets/out/zero_shot_prompt_feat.npz}
PROMPT_TEXT_FILE=${PCM_TEST_PROMPT_TEXT:-$REPO/assets/zero_shot_prompt.txt}
PATCH_LEN=7056

missing=()
[[ -x $BIN ]] || missing+=("pcm-sink-test 可执行文件: $BIN")
[[ -f $MODEL ]] || missing+=("模型 GGUF: $MODEL")
[[ -f $TOKENIZER ]] || missing+=("分词器 GGUF: $TOKENIZER")
[[ -f $PROMPT_FEAT ]] || missing+=("参考音色 NPZ: $PROMPT_FEAT")
[[ -f $PROMPT_TEXT_FILE ]] || missing+=("参考转写: $PROMPT_TEXT_FILE")
if ((${#missing[@]})); then
    echo "缺少集成测试资产：" >&2
    printf '  %s\n' "${missing[@]}" >&2
    exit 1
fi

PROMPT_TEXT=$(cat "$PROMPT_TEXT_FILE")
WORKDIR=$(mktemp -d "${TMPDIR:-/tmp}/voxcpm-pcm-sink-XXXXXX")
trap 'rm -rf "$WORKDIR"' EXIT

# 保留 F16 的候选默认关闭三个 QC 开关，避免主机侧重新量化。
export VOXCPM_PREFILL_QC=off
export VOXCPM_LM_QC=off
export VOXCPM_DIT_QC=off

run_sink() {
    local tag=$1 n=$2
    shift 2
    local out="$WORKDIR/${tag}.wav"
    local log="$WORKDIR/${tag}.log"
    if ! "$BIN" --model "$MODEL" --tokenizer "$TOKENIZER" --prompt-feat "$PROMPT_FEAT" \
        --prompt-text "$PROMPT_TEXT" --text "单元测试。" --seed 20260920 --timesteps 10 \
        --backend cpu --threads 3 --disable-time-stretch --min-len "$n" --max-frames "$n" --out "$out" "$@" >"$log" 2>&1; then
        echo "FAIL pcm-sink $tag" >&2
        cat "$log" >&2
        return 1
    fi
    expect_samples "$log" "$n"
}

expect_samples() {
    local log=$1 n=$2
    local frames samples
    frames=$(sed -n 's/.*帧数=\([0-9][0-9]*\).*/\1/p' "$log" | tail -n 1)
    samples=$(sed -n 's/.*sink writes=[0-9][0-9]* samples=\([0-9][0-9]*\).*/\1/p' "$log" | tail -n 1)
    if [[ -z $frames || -z $samples ]]; then
        echo "无法解析帧数或样本数: $log" >&2
        cat "$log" >&2
        return 1
    fi
    local want=$((n * PATCH_LEN))
    if [[ $frames -ne $n || $samples -ne $want ]]; then
        echo "未变速帧数或样本数不符: expected_frames=$n frames=$frames samples=$samples want=$want" >&2
        cat "$log" >&2
        return 1
    fi
    echo "PASS pcm-sink samples frames=$frames samples=$samples"
}

# REPACK 关闭时也要校验 lane 请求，避免主机短路吞掉拼写错误。
for lane in ture on; do
    if VOXCPM_VAE_REPACK=off VOXCPM_VAE_Q8_LANE="$lane" run_sink "bad-$lane" 1 2>/dev/null; then
        echo "意外接受 VAE_REPACK=off VAE_Q8_LANE=$lane" >&2
        exit 1
    fi
    grep -F "[P0] VOXCPM_VAE_Q8_LANE=$lane " "$WORKDIR/bad-$lane.log"
done

# 禁止提前 stop，固定每批 3 个 patch，覆盖整批与两种尾包长度。
for n in 1 2 3 4 7; do
    run_sink "frames-$n" "$n" --vae-decode-every 3 --serial-vae
done

run_sink n1 4 --vae-decode-every 1 --serial-vae
run_sink parallel 7 --parallel-vae
cmp "$WORKDIR/frames-7.wav" "$WORKDIR/parallel.wav"

# 回调取消与异常：pcm-sink-test 在环境变量下自行判定退出码
for env_name in PCM_TEST_CANCEL PCM_TEST_THROW_WRITE PCM_TEST_THROW_FINISH PCM_TEST_FAIL_FINISH; do
    out="$WORKDIR/${env_name}.wav"
    log="$WORKDIR/${env_name}.log"
    if ! env "$env_name=1" "$BIN" --model "$MODEL" --tokenizer "$TOKENIZER" --prompt-feat "$PROMPT_FEAT" \
        --prompt-text "$PROMPT_TEXT" --text "单元测试。" --seed 20260920 --timesteps 10 \
        --backend cpu --threads 3 --disable-time-stretch --max-frames 3 --out "$out" >"$log" 2>&1; then
        echo "FAIL pcm-sink $env_name" >&2
        cat "$log" >&2
        exit 1
    fi
    echo "PASS pcm-sink $env_name"
done


# 七个 patch 正好有三次回调，第三次为尾包。在同进程注入取消和异常。
PCM_TEST_RECOVER=1 run_sink recovery 7 --parallel-vae
cmp "$WORKDIR/frames-7.wav" "$WORKDIR/recovery.wav"

# 纯流式输出对比回调的全部 float 位，包含 Sonic flush。
args=(--model "$MODEL" --tokenizer "$TOKENIZER" --prompt-feat "$PROMPT_FEAT"
    --prompt-text "$PROMPT_TEXT" --text "单元测试。" --seed 20260920 --timesteps 10
    --backend cpu --threads 3 --min-len 7 --max-frames 7)
for speed in --disable-time-stretch --enable-time-stretch; do
    for mode in --serial-vae --parallel-vae; do
        "${BIN%/*}/tts-bin" "${args[@]}" "$speed" "$mode" --pcm-f32 "$WORKDIR/$mode.f32" 2>"$WORKDIR/$mode.log"
        grep -E '^\[buffers\] history=5 .* wav=0 ' "$WORKDIR/$mode.log"
    done
    cmp "$WORKDIR/--serial-vae.f32" "$WORKDIR/--parallel-vae.f32"
    if [[ $speed == --disable-time-stretch ]]; then
        test "$(stat -c %s "$WORKDIR/--serial-vae.f32")" -eq $((7 * PATCH_LEN * 4))
    fi
done
echo "PASS pcm-sink integration"
