#!/usr/bin/env bash
# 仅适用于 VoxCPM-0.5B 蒸馏模型。VoxCPM1.5 双分支不命中五列内核。
# P0-2：DiT 五列内核输出行分配 off / even / auto 的串行 RTF 对照（QCS8550）。
#
# 从主机 inference/ 目录执行：bash scripts/dit_split_ab.sh [轮数，默认 6]
# 前置：build-qcs8550 已按 README 交叉编译并同步到 qu:code/voxcpm1.5-qcom/，且通过同配置 L4。
#
# 三组仅 VOXCPM_DIT_ROW_SPLIT 不同：off 不绑核均分（旧行为），even 绑核均分，
# auto 绑核并按核加权。每轮三组交错，轮间轮换顺序以摊平热漂移；克隆音色、
# seed 42、10 步、tempo 0.85，关闭全部画像。结果写入
# ../assets/out/rtf-p0-2/qcs8550/<run-id>/（run-id 默认带时间戳，可用 RUN_ID 指定）：
# 逐轮日志与 WAV、WAV SHA256、每组代表轮与常规中位数的 summary.txt。
#
# 口径：summary.txt 的“代表轮”沿用原脚本，取六轮按 RTF 排序后的第 3 轮，其 prefill、
# decode 等字段都来自同一轮；“中位数”对各列分别取排序后第 3、4 个值的平均。
set -euo pipefail
cd "$(dirname "$0")/.."
rounds="${1:-6}"
run="${RUN_ID:-qcs8550-$(date +%Y%m%d-%H%M%S)}"
rel="assets/out/rtf-p0-2/qcs8550/$run"

[[ $rounds =~ ^[1-9][0-9]*$ && $run =~ ^[a-zA-Z0-9_][a-zA-Z0-9._-]*$ ]] || { echo "轮数或 RUN_ID 无效" >&2; exit 2; }
[[ ! -e "../$rel" ]] || { echo "RUN_ID 已存在，请换用新目录" >&2; exit 2; }
ssh qu bash -se -- "$run" "$rounds" <<'BOARD' >/dev/null
cd ~/code/voxcpm1.5-qcom/inference
run=$1
rounds=$2
R=../assets/out/rtf-p0-2/qcs8550/$run
mkdir -p "$(dirname "$R")"
mkdir "$R"
export LD_LIBRARY_PATH=$PWD/build-qcs8550/ggml/src
export VOXCPM_LM_QC=cpu_q4 VOXCPM_LM_QC_SCOPE=mlp
export VOXCPM_DIT_QC=cpu_q4 VOXCPM_DIT_QC_SCOPE=mlp VOXCPM_PREFILL_QC=cpu_q8
export OMP_NUM_THREADS=3
unset VOXCPM_PROFILE_OPS VOXCPM_PIPELINE_TRACE VOXCPM_DIT_FMLAL
# CPU 相关热区（cpu-*、cpuss-*）的最高温，单位 0.001 °C。全部热区的最大值来自 PMIC，不代表 CPU。
temp() {
    local z v
    for z in /sys/class/thermal/thermal_zone*; do
        case "$(cat "$z/type" 2>/dev/null)" in
            cpu-*|cpuss-*)
                v=$(cat "$z/temp" 2>/dev/null)
                [ -n "$v" ] && [ "$v" -gt 0 ] && echo "$v"
                ;;
        esac
    done | sort -n | tail -1
}
{
    echo "date: $(date '+%F %T %Z')  kernel: $(uname -r)"
    bin=build-qcs8550/examples/tts-bin
    lib=$(readlink -f build-qcs8550/ggml/src/libggml-cpu.so.0)
    echo "sha256: tts-bin=$(sha256sum "$bin" | cut -d' ' -f1) libggml-cpu=$(sha256sum "$lib" | cut -d' ' -f1)"
    for c in 5 6 7; do
        d=/sys/devices/system/cpu/cpu$c/cpufreq
        printf 'cpu%s: governor=%s cur_khz=%s min_khz=%s max_khz=%s\n' "$c" "$(cat "$d/scaling_governor")" \
            "$(cat "$d/scaling_cur_freq")" "$(cat "$d/scaling_min_freq")" "$(cat "$d/cpuinfo_max_freq")"
    done
    echo "cpu thermal zones at start (0.001 °C):"
    for z in /sys/class/thermal/thermal_zone*; do
        case "$(cat "$z/type" 2>/dev/null)" in
            cpu-*|cpuss-*) printf '  %s=%s\n' "$(cat "$z/type")" "$(cat "$z/temp")" ;;
        esac
    done
} > "$R/board.txt"
run_one() {  # 组别 句长 轮次 文本
    mkdir -p "$R/$1-$2"
    local before after
    before=$(temp)
    if ! OMP_NUM_THREADS=3 VOXCPM_DIT_ROW_SPLIT=$1 taskset -c 5-7 ./build-qcs8550/examples/tts-bin --backend cpu --threads 3 \
        --model ../models/voxcpm1-0.5b-distill-unified-q4_0.gguf --tokenizer ../models/voxcpm-tokenizer.gguf \
        --prompt-feat ../assets/out/zero_shot_prompt_feat.npz --prompt-text "$(cat ../assets/zero_shot_prompt.txt)" \
        --text "$4" --seed 42 --timesteps 10 --enable-time-stretch --tempo 0.85 \
        --out "$R/$1-$2/run$3.wav" > "$R/$1-$2/run$3.log" 2>&1; then
        echo "合成失败 $1 $2 run$3" >&2
        echo "RUN_FAILED" >> "$R/$1-$2/run$3.log"
    fi
    after=$(temp)
    echo "$1 $2 run$3 cpu_temp_c_before=$((${before:-0} / 1000)) cpu_temp_c_after=$((${after:-0} / 1000))" >> "$R/temps.log"
}
# 轮换顺序：每组的冷热位置在各轮间均摊。temps.log 按实际执行顺序记录，可还原每轮的先后。
for r in $(seq 1 "$rounds"); do
    case $(( (r - 1) % 3 )) in
        0) order="off even auto" ;;
        1) order="even auto off" ;;
        2) order="auto off even" ;;
    esac
    echo "round $r order: $order" >> "$R/temps.log"
    for arm in $order; do
        run_one "$arm" short "$r" '你好，欢迎体验端侧语音合成。'
        run_one "$arm" long "$r" '你好，欢迎体验 VoxCPM 语音合成模型。'
    done
done
BOARD

mkdir -p "../$rel"
rsync -a "qu:code/voxcpm1.5-qcom/$rel/" "../$rel/"

bash scripts/dit_split_summary.sh "../$rel" "$rounds"
