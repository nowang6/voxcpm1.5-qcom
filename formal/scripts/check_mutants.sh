#!/usr/bin/env bash
# check_mutants.sh —— 运行 tla/mutations/*.cfg，逐个断言：列出的 Reach_* 在可达遍中全部命中、
# 性质遍的违反集合（含 Deadlock）恰等于 cfg 的 "\* expect-violation"。
# 用法：check_mutants.sh [--jobs N] [--run <name>]。任一变体不满足即退出码 1。
set -uo pipefail
# lint: no-set-e: 本脚本逐项汇总变体结果后再统一返回非零，不能在首个差异处中止。
# shellcheck source=tlc_lib.sh
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/tlc_lib.sh"

jobs=4
run_name="mutants-$(date +%Y%m%d-%H%M%S)"
while [ $# -gt 0 ]; do
    case "$1" in
        --jobs) jobs=$2; shift 2 ;;
        --run) run_name=$2; shift 2 ;;
        *) printf 'unknown argument: %s\n' "$1" >&2; exit 2 ;;
    esac
done
bash "$FORMAL_ROOT/scripts/run_all.sh" --glob 'mutations/*' --jobs "$jobs" --run "$run_name"
summary="$FORMAL_ROOT/out/$run_name/summary.tsv"

# summary.tsv 列：cfg module status verdict generated distinct depth time_s violated temporal deadlock
#               reach_status reach_hit reach_miss expected actual ok
printf '| 变体 | 状态 | 预期违反 | 实际违反 | 可达未命中 | 结论 |\n|---|---|---|---|---|---|\n'
awk -F'\t' 'NR > 1 {
    name = $1; sub(/^mutations\//, "", name); sub(/\.cfg$/, "", name)
    printf "| %s | %s | %s | %s | %s | %s |\n", name, $3, ($15 == "" ? "无" : $15), ($16 == "" ? "无" : $16),
           ($14 == "" ? "全部命中" : $14), ($17 == 1 ? "命中" : "**不符**")
    if ($17 != 1) {
        bad++
        printf "MISMATCH %s: expected=[%s] actual=[%s] reach_miss=[%s] status=%s reach_status=%s\n", \
               name, $15, $16, $14, $3, $12 > "/dev/stderr"
    }
}
END { if (bad > 0) exit 1 }' "$summary" && printf 'all mutants matched expectation\n'
