#!/usr/bin/env bash
# 量化 QA 链一键回归（docs/quantization-qa.md 分层口径，L0 → L2）：
#   1. fp16 自对照哨兵（应全零，验证脚本自身正确性）
#   2. L0 块级校验（全文件反量化 vs fp16，格式理论上界 + 结构断言）
#   3. L1 主验收轨（真实录制输入硬断言，验收结论唯一来源）+ 压力轨（信息级）
#   4. L1 单步辅验（vs 原仓 fp32）
#   5. L2 C++ 实现对拍（可选：inference 构建后生效，隔离实现差异）
#
# 用法（需先构建 quantize 并产出 models/<来源与实验名>-{fp16,q4_0}.gguf）：
#   cd model-export && source .venv/bin/activate && cd ..
#   ./quantization/run_qa.sh [候选产物.gguf] [--report-only]
# 默认验收 CFG-PTQ 候选（VoxCPM1.5）；fp16 基准按产物名自动联动（-q4_0.gguf → -fp16.gguf），
# FP16_GGUF 显式覆盖（官方口径：./quantization/run_qa.sh models/voxcpm1.5-0.5b-official-q4_0.gguf）。
# SKIP_L2=1 显式跳过 L2（仅检查量化时使用；日志会标明"L2 未运行"）。
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/scripts/lib/model-paths.sh"
MODELS="$ROOT/models"
FP16_GGUF="${FP16_GGUF:-}"
PRODUCT="$MODELS/$CFG_Q4"
if [[ $# -gt 0 && "$1" != --* ]]; then
    PRODUCT="$1"
    shift
fi
if [[ $# -gt 1 || ( $# -eq 1 && "$1" != --report-only ) ]]; then
    echo "用法: $0 [候选产物.gguf] [--report-only]" >&2
    exit 2
fi
if [[ -z "$FP16_GGUF" ]]; then
    FP16_GGUF=$(fp16_baseline "$PRODUCT")
fi
REPORT_ONLY="${1:-}"
SKIP_L2="${SKIP_L2:-0}"
PY="${PYTHON:-python}"
if [[ "$SKIP_L2" != 1 && -n "${PREFILL_BIN:-}" ]]; then
    [[ -f "$PREFILL_BIN" && -x "$PREFILL_BIN" ]] || { echo "[run_qa] PREFILL_BIN 不可执行: $PREFILL_BIN" >&2; exit 1; }
    PREFILL_BIN="$(realpath -- "$PREFILL_BIN")"
else
    PREFILL_BIN="$ROOT/inference/build-host/examples/voxcpm-prefill-forward"
fi

[[ -f "$PRODUCT" ]] || { echo "[run_qa] 产物不存在: $PRODUCT" >&2; exit 1; }
[[ -f "$FP16_GGUF" ]] || { echo "[run_qa] fp16 基准不存在: $FP16_GGUF" >&2; exit 1; }
PRODUCT="$(realpath -- "$PRODUCT")"
FP16_GGUF="$(realpath -- "$FP16_GGUF")"

cd "$ROOT/quantization"

echo "================ [0/5] fp16 自对照哨兵（应全零） ================"
"$PY" validate_prefill_q4_0.py --gguf "$FP16_GGUF" --fp16 "$FP16_GGUF"

echo "================ [1/5] L0 块级校验（全文件理论上界） ================"
"$PY" validate_block_level.py --gguf "$PRODUCT" --fp16 "$FP16_GGUF" "$@"

echo "================ [2/5] L1 主验收轨（真实录制输入，硬断言） ================"
"$PY" validate_prefill_q4_0.py --gguf "$PRODUCT" --fp16 "$FP16_GGUF" "$@"

echo "================ [3/5] L1 单步辅验（Base LM / Residual LM / Feat Encoder） ================"
"$PY" validate_base_lm_q4_0.py --gguf "$PRODUCT"
"$PY" validate_residual_lm_q4_0.py --gguf "$PRODUCT"
"$PY" validate_feat_encoder_q4_0.py --gguf "$PRODUCT"

if [[ "$REPORT_ONLY" == --report-only ]]; then
    echo "仅诊断，未执行 L0/L1 数值门槛验收"
fi
if [[ "$SKIP_L2" == "1" ]]; then
    echo "================ [4/5] L2 C++ 实现对拍：跳过（SKIP_L2=1） ================"
    echo "================ L0/L1 已完成，L2 未运行 ================"
    exit 0
fi

echo "================ [4/5] L2 C++ 实现对拍（门槛表硬断言） ================"
if [[ -x "$PREFILL_BIN" ]]; then
    echo "L2 使用: $PREFILL_BIN"
    mkdir -p "$ROOT/assets/out"
    (cd "$ROOT/inference" && "$PREFILL_BIN" --model "$PRODUCT")
else
    echo "跳过：未构建 $PREFILL_BIN"
    echo "（cd \"$ROOT/inference\" && cmake -B build-host -DCMAKE_BUILD_TYPE=Release && cmake --build build-host -j）"
    echo "================ L0/L1 已完成，L2 未运行 ================"
    exit 0
fi

if [[ "$REPORT_ONLY" != --report-only ]]; then
    echo "================ QA 链全部通过 ✔ 产物: $PRODUCT ================"
fi
