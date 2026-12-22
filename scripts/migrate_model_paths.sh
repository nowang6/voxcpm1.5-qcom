#!/usr/bin/env bash
# 本地旧产物原地改名，保留相对链接。跳过缺失项，遇到冲突停止，允许重复执行。
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

migrate_file() {
    local old=$1 new=$2
    [[ -f "$old" ]] || return 0
    if [[ -e "$new" || -L "$new" ]]; then
        [[ "$old" -ef "$new" ]] && return 0
        echo "目标已存在，保留两份文件，请核对 $old 和 $new" >&2
        return 1
    fi
    [[ ! -L "$old" ]] || { echo "请核对旧链接 $old" >&2; return 1; }
    mkdir -p "$(dirname "$new")"
    mv -nT -- "$old" "$new"
    ln -sr -- "$new" "$old"
    echo "$old -> $new"
}

# Git 不会搬迁被忽略的训练产物。旧工作区保留原虚拟环境，新目录用 uv sync 建环境。
if [[ -d dit-qat/runs && ! -L dit-qat && ! -L dit-qat/runs ]]; then
    if [[ -e dit-qat-distill/runs || -L dit-qat-distill/runs ]]; then
        echo "两处 runs 都存在，请核对实验目录" >&2
        exit 1
    fi
    mv -nT dit-qat/runs dit-qat-distill/runs
fi

source scripts/lib/model-paths.sh
migrate_file assets/mock/dit_distill.npz assets/mock/references/cfg/k12_single_v1/dit.npz
migrate_file assets/weights/unified.safetensors assets/weights/official/unified.safetensors
migrate_file assets/weights-distill/unified.safetensors assets/weights/cfg/k12_single_v1/unified.safetensors
for old in assets/qat/*/unified.safetensors assets/qat/*/dit_distill.npz; do
    exp=$(basename "$(dirname "$old")")
    if [[ $old == *.npz ]]; then
        # frame13 等诊断目录也保存旧录制，不属于 QAT 学生。
        [[ -f "assets/qat/$exp/unified.safetensors" ]] || continue
        migrate_file "$old" "assets/mock/references/cfg-qat/$exp/dit.npz"
    else
        migrate_file "$old" "assets/weights/cfg-qat/$exp/unified.safetensors"
    fi
done

prefix=models/voxcpm1.5-0.5b
for old in "$prefix"-{distill-unified,distill-qat,unified}-*.{gguf,json}; do
    [[ -f $old ]] || continue
    new=$(canonical_model_name "${old##*/}")
    migrate_file "$old" "models/$new"
done
