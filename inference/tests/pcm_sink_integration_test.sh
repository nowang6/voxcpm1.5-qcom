#!/usr/bin/env bash
# pcm-sink 集成测试：真实 GGUF + 分词器 + 参考音色，核对串行/并行 VAE、回调取消与异常、
# PCM 与 WAV 一致性，以及 max_frames=1/2/3/4/7 的未变速样本总数。
# 由 CTest 在 VOXCPM_BUILD_INTEGRATION_TESTS=ON 时注册；缺资产时列出具体缺项后失败。
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
REPO=$(cd "$ROOT/.." && pwd)
BIN=${PCM_SINK_BIN:-$ROOT/build-host/examples/pcm-sink-test}
MODEL=${PCM_TEST_MODEL:-$REPO/models/voxcpm1.5-0.5b-distill-unified-fp16.gguf}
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

# FP16 候选默认关闭三个 QC 开关，避免主机侧重新量化。
export VOXCPM_PREFILL_QC=off
export VOXCPM_LM_QC=off
export VOXCPM_DIT_QC=off

run_sink() {
    local tag=$1
    shift
    local out="$WORKDIR/${tag}.wav"
    local log="$WORKDIR/${tag}.log"
    if ! "$BIN" --model "$MODEL" --tokenizer "$TOKENIZER" --prompt-feat "$PROMPT_FEAT" \
        --prompt-text "$PROMPT_TEXT" --text "单元测试。" --seed 20260920 --timesteps 10 \
        --backend cpu --threads 3 --disable-time-stretch --out "$out" "$@" >"$log" 2>&1; then
        echo "FAIL pcm-sink $tag" >&2
        cat "$log" >&2
        return 1
    fi
    printf '%s\n' "$log"
}

expect_samples() {
    local log=$1
    local frames samples
    frames=$(sed -n 's/.*帧数=\([0-9][0-9]*\).*/\1/p' "$log" | tail -n 1)
    samples=$(sed -n 's/.*sink writes=[0-9][0-9]* samples=\([0-9][0-9]*\).*/\1/p' "$log" | tail -n 1)
    if [[ -z $frames || -z $samples ]]; then
        echo "无法解析帧数或样本数: $log" >&2
        cat "$log" >&2
        return 1
    fi
    local want=$((frames * PATCH_LEN))
    if [[ $samples -ne $want ]]; then
        echo "未变速样本数不符: frames=$frames samples=$samples want=$want" >&2
        cat "$log" >&2
        return 1
    fi
    echo "PASS pcm-sink samples frames=$frames samples=$samples"
}

# 生成上限 1/2/3/4/7：按实际生成 patch 数核对未变速样本
for n in 1 2 3 4 7; do
    log=$(run_sink "frames-$n" --max-frames "$n" --serial-vae)
    expect_samples "$log"
    frames=$(sed -n 's/.*帧数=\([0-9][0-9]*\).*/\1/p' "$log" | tail -n 1)
    if [[ $frames -gt $n ]]; then
        echo "max_frames=$n 但生成了 $frames 帧" >&2
        exit 1
    fi
done

# N=1 预热图与稳态图切换
log=$(run_sink "n1" --max-frames 4 --vae-decode-every 1 --serial-vae)
expect_samples "$log"

# 并行 VAE：PCM 与 WAV 仍须逐字节一致
log=$(run_sink "parallel" --max-frames 3 --parallel-vae)
expect_samples "$log"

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

echo "PASS pcm-sink integration"
