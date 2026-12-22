#!/usr/bin/env bash
# lint: no-set-e: 由调用者决定 errexit
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../config/model-defaults.env" || return 1

# 只替换来源前缀与末尾策略，保留实验名中的连字符。
canonical_model_name() {
    local name=$1 prefix=voxcpm1.5-0.5b- suffix=.${1##*.}
    if [[ $name == *_info.json ]]; then suffix=_info.json; fi
    name=${name%"$suffix"}
    case "$name" in
        "$prefix"distill-unified-*) name=${CFG_FP16%fp16.gguf}${name#"$prefix"distill-unified-} ;;
        "$prefix"distill-qat-*) name=${prefix}cfg-qat-${name#"$prefix"distill-qat-} ;;
        "$prefix"unified-*) name=${prefix}official-${name#"$prefix"unified-} ;;
    esac
    printf '%s%s\n' "${name%-f16-q4_0}" "$suffix"
}

model_profile() {
    local name
    name=$(canonical_model_name "$1") || return 1
    case "$name" in
        voxcpm1.5-*-fp16.gguf) echo off ;;
        voxcpm1.5-*-cfg-*-q4_0.gguf) echo distill-21 ;;
        voxcpm1.5-*-official-q4_0.gguf) echo official ;;
        "$CFG_DEPLOY"|voxcpm1.5-*-cfg-*-fsq_lm10.gguf) echo dit-only ;;
        voxcpm1.5-*-cfg-*-dit_fsq_*.gguf|voxcpm1.5-*-official-*.gguf) echo off ;;
        *) echo "无法识别模型，请提供同源 GGUF" >&2; return 1 ;;
    esac
}

# 推导时保留目录和来源的旧拼写，兼容未迁移的普通文件及旧链接。
fp16_baseline() {
    local candidate=${1%-f16-q4_0.gguf}
    if [[ $candidate != "$1" ]]; then candidate+=.gguf; fi
    case "${candidate##*-}" in
        dit_fsq_lm10.gguf|dit_fsq_mat[0-9]*.gguf|fsq_lm10.gguf|fsq_mat19_gptq149_a12.gguf|q4_0.gguf) printf '%s-fp16.gguf\n' "${candidate%-*}" ;;
        *) echo "请用 FP16_GGUF 指定同源 FP16 基准" >&2; return 2 ;;
    esac
}
