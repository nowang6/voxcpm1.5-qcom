#!/usr/bin/env bash
# run_tlc.sh —— 对一个模块 + 配置运行一次 TLC。日志、元数据与错误轨迹落在 out/<run>/<cfg-id>/。
# 用法：run_tlc.sh <module.tla> <cfg> [run_dir]
# 退出码：0 = TLC 跑完（无论是否有违反，见 result.tsv），1 = 超时或 TLC 自身错误。
set -euo pipefail
# shellcheck source=tlc_lib.sh
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/tlc_lib.sh"

usage() {
    printf 'usage: run_tlc.sh <module.tla> <cfg> [run_dir]\n' >&2
    exit 2
}
if [ $# -lt 2 ] || [ $# -gt 3 ]; then
    usage
fi
spec=$(readlink -f -- "$1")
cfg=$(readlink -f -- "$2")
cfg_id=$(basename -- "${cfg%.cfg}")
run_dir=${3:-"$FORMAL_ROOT/out/manual/$cfg_id"}
if [ ! -f "$TLA2TOOLS" ]; then
    printf 'tla2tools.jar not found: %s (run scripts/fetch_tools.sh)\n' "$TLA2TOOLS" >&2
    exit 1
fi
mkdir -p -- "$run_dir"
run_dir=$(cd -- "$run_dir" && pwd)
log="$run_dir/tlc.log"
result="$run_dir/result.tsv"

rc=0
# cfg 可用 "\* deadlock-check: off" 关闭死锁检测（TLC 遇死锁即停止，关闭后才能继续查活性）。
extra_opts=()
if [ "$(read_cfg_meta "$cfg" deadlock-check)" = "off" ]; then
    extra_opts+=(-deadlock)
fi
(
    cd -- "$run_dir"
    timeout --foreground "$TLC_TIMEOUT" "$JAVA_BIN" -XX:+UseParallelGC -Xmx8g \
        "-DTLA-Library=$(tla_library_path)" \
        -cp "$TLA2TOOLS" tlc2.TLC \
        -config "$cfg" -workers "$TLC_WORKERS" -lncheck final -difftrace -continue \
        -coverage 1 -noGenerateSpecTE -metadir "$run_dir/" ${extra_opts[@]+"${extra_opts[@]}"} "$spec" >"$log" 2>&1
) || rc=$?

if [ "$rc" -eq 124 ]; then
    status=timeout
elif grep -E '^Error: ' "$log" \
    | grep -v -E '^Error: (Invariant [A-Za-z0-9_]+ is violated\.|Temporal propert(y|ies) .*violated\.|Deadlock reached\.|The behavior up to this point is:|The following behavior constitutes a counter-example:)' \
    | grep -q .; then
    status=error
elif grep -q -E '^(Error: )?Deadlock reached\.' "$log"; then
    status=deadlock
elif grep -q 'states generated, [0-9]* distinct states found, 0 states left on queue' "$log"; then
    status=complete
else
    status=incomplete
fi
parsed=$(parse_tlc_log "$log")
printf 'rc\tstatus\tverdict\tgenerated\tdistinct\tdepth\ttime_s\tviolated\ttemporal\tdeadlock\n%s\t%s\t%s\n' \
    "$rc" "$status" "$parsed" | tee -- "$result"
# 完整结束、超时或以死锁终止均视为"跑完"（结论见 result.tsv）；解析/求值错误返回 1。
if [ "$status" = complete ] || [ "$status" = timeout ] || [ "$status" = deadlock ]; then
    exit 0
fi
exit 1
