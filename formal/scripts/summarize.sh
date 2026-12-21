#!/usr/bin/env bash
# summarize.sh —— 把 run_all.sh 的 summary.tsv 渲染为 Markdown（stdout），供撰写 reports/*.md。
# 用法：summarize.sh <run_dir> [--zero]；--zero 额外列出各配置覆盖计数为 0 的动作（未覆盖分支）。
set -euo pipefail
# shellcheck source=tlc_lib.sh
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/tlc_lib.sh"

if [ $# -lt 1 ] || [ $# -gt 2 ]; then
    printf 'usage: summarize.sh <run_dir> [--zero]\n' >&2
    exit 2
fi
run_dir=$(readlink -f -- "$1")
show_zero=${2:-}
summary="$run_dir/summary.tsv"
if [ ! -f "$summary" ]; then
    printf 'no summary.tsv in %s\n' "$run_dir" >&2
    exit 1
fi

# 列：cfg module status verdict generated distinct depth time_s violated temporal deadlock
#     reach_status reach_hit reach_miss expected actual ok
awk -F'\t' '
    NR == 1 { next }
    {
        mod = $2; sub(/^tla\//, "", mod); sub(/\/.*/, "", mod)
        if (!(mod in seen)) { order[++n] = mod; seen[mod] = 1 }
        viol = ($9 == "" ? "-" : $9)
        if ($10 != "") viol = viol " " $10
        if ($11 == 1) viol = viol " Deadlock"
        rows[mod] = rows[mod] sprintf("| %s | %s | %s | %s | %s | %s | %s | %s | %s |\n",
            $1, $3, $5, $6, $7, $8, viol, ($14 == "" ? "全部" : $14), ($17 == 1 ? "通过" : "**未通过**"))
    }
    END {
        for (i = 1; i <= n; i++) {
            m = order[i]
            printf "### %s\n\n", m
            printf "| 配置 | 状态 | 生成 | 不同 | 深度 | 耗时 s | 违反 | 可达未命中 | 结论 |\n|---|---|---:|---:|---:|---:|---|---|---|\n"
            printf "%s", rows[m]
            printf "\n"
        }
    }
' "$summary"

if [ "$show_zero" = --zero ]; then
    printf '### 零覆盖动作（性质遍，按配置）\n\n'
    for log in "$run_dir"/*/tlc.log; do
        [ -f "$log" ] || continue
        cfg_id=$(basename -- "$(dirname -- "$log")")
        zeros=$(grep -E '^<[A-Z][A-Za-z0-9_]* line' "$log" | awk -F'>' '$2 ~ /^ *0(:0)?$/ { sub(/^</, "", $1); sub(/ line.*/, "", $1); printf "%s ", $1 }')
        if [ -n "$zeros" ]; then
            printf -- '- %s：%s\n' "$cfg_id" "$zeros"
        fi
    done
fi
