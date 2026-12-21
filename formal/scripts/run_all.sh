#!/usr/bin/env bash
# run_all.sh —— 遍历 TLC 配置矩阵，逐个运行并汇总到 out/<run>/summary.tsv。
# 用法：run_all.sh [--glob '<pattern>'] [--jobs N] [--run <name>]
#   pattern 匹配相对 formal/tla/ 的路径（如 'p0/*'、'mutations/*'、'p1/*'），默认全部。
#   每个 cfg 以 "\* module:" 指定模块，"\* expect: pass" 或 "\* expect-violation: X Y" 给出期望。
#   每个 cfg 跑两遍：性质遍（去掉 Reach_* 不变式）与可达遍（只保留 Reach_*）。TLC 对每个状态
#   只报告首个被违反的不变式，同一状态既命中目标又违反性质时会互相遮蔽，两遍可消除遮蔽。
#   ok=1 要求：性质遍完整结束（或以期望中的 Deadlock 终止）、非 Reach 违反集合恰等于期望、
#   列出的 Reach_* 在可达遍中全部命中。
set -euo pipefail
# shellcheck source=tlc_lib.sh
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/tlc_lib.sh"

glob='.*'
jobs=1
run_name="run-$(date +%Y%m%d-%H%M%S)"
while [ $# -gt 0 ]; do
    case "$1" in
        --glob) glob=$2; shift 2 ;;
        --jobs) jobs=$2; shift 2 ;;
        --run) run_name=$2; shift 2 ;;
        *) printf 'unknown argument: %s\n' "$1" >&2; exit 2 ;;
    esac
done
out_root="$FORMAL_ROOT/out/$run_name"
mkdir -p -- "$out_root"
summary="$out_root/summary.tsv"

mapfile -t cfgs < <(cd -- "$FORMAL_ROOT/tla" && find . -name '*.cfg' | sed 's|^\./||' | grep -E -- "$glob" | sort)
if [ ${#cfgs[@]} -eq 0 ]; then
    printf 'no configs matched: %s\n' "$glob" >&2
    exit 2
fi
printf 'run=%s configs=%d jobs=%d\n' "$run_name" "${#cfgs[@]}" "$jobs" >&2

# 并行时按核数均分各 TLC 的 worker 数，避免超订。
if [ "$jobs" -gt 1 ]; then
    cores=$(nproc)
    export TLC_WORKERS=$(( (cores + jobs - 1) / jobs ))
fi

sort_words() { tr ' ' '\n' | awk 'NF' | sort | tr '\n' ' ' | sed 's/ $//'; }

# 由 cfg 派生性质遍与可达遍配置。
derive_cfgs() {
    local cfg=$1 props=$2 reach=$3
    awk '/^INVARIANT / { out = ""; for (i = 2; i <= NF; i++) if ($i !~ /^Reach_/) out = out " " $i
                         if (out != "") print "INVARIANT" out; next }
         { print }' "$cfg" >"$props"
    awk '/^INVARIANT / { out = ""; for (i = 2; i <= NF; i++) if ($i ~ /^Reach_/) out = out " " $i
                         if (out != "") print "INVARIANT" out; next }
         { print }' "$cfg" >"$reach"
}

run_one() {
    local rel=$1
    local cfg="$FORMAL_ROOT/tla/$rel"
    local module cfg_id dir
    module=$(read_cfg_meta "$cfg" module)
    cfg_id=$(basename -- "${rel%.cfg}")
    dir="$out_root/$cfg_id"
    mkdir -p -- "$dir" "$dir.reach"
    derive_cfgs "$cfg" "$dir/cfg.props.cfg" "$dir.reach/cfg.reach.cfg"
    bash "$FORMAL_ROOT/scripts/run_tlc.sh" "$FORMAL_ROOT/$module" "$dir/cfg.props.cfg" "$dir" >"$dir.runner.log" 2>&1 || true
    if grep -q '^INVARIANT Reach_' "$dir.reach/cfg.reach.cfg"; then
        bash "$FORMAL_ROOT/scripts/run_tlc.sh" "$FORMAL_ROOT/$module" "$dir.reach/cfg.reach.cfg" "$dir.reach" >"$dir.reach.runner.log" 2>&1 || true
    fi
}

running=0
for rel in "${cfgs[@]}"; do
    run_one "$rel" &
    running=$((running + 1))
    if [ "$running" -ge "$jobs" ]; then
        wait -n || true
        running=$((running - 1))
    fi
done
wait || true

read_result() {
    # read_result <result.tsv> <field>：读取数据行的某一列（rc status verdict generated distinct
    # depth time_s violated temporal deadlock）。
    local idx
    case "$2" in
        rc) idx=1 ;; status) idx=2 ;; verdict) idx=3 ;; generated) idx=4 ;; distinct) idx=5 ;;
        depth) idx=6 ;; time_s) idx=7 ;; violated) idx=8 ;; temporal) idx=9 ;; deadlock) idx=10 ;;
        *) return 1 ;;
    esac
    tail -n 1 "$1" | awk -F'\t' -v i="$idx" '{ print $i }'
}

printf 'cfg\tmodule\tstatus\tverdict\tgenerated\tdistinct\tdepth\ttime_s\tviolated\ttemporal\tdeadlock\treach_status\treach_hit\treach_miss\texpected\tactual\tok\n' >"$summary"
for rel in "${cfgs[@]}"; do
    cfg="$FORMAL_ROOT/tla/$rel"
    cfg_id=$(basename -- "${rel%.cfg}")
    dir="$out_root/$cfg_id"
    result="$dir/result.tsv"
    module=$(read_cfg_meta "$cfg" module)
    expected=$(read_cfg_meta "$cfg" expect-violation | sort_words)
    reach_list=$(awk '/^INVARIANT / { for (i = 2; i <= NF; i++) if ($i ~ /^Reach_/) print $i }' "$cfg" | sort_words)
    if [ ! -f "$result" ]; then
        printf '%s\t%s\tmissing\t\t0\t0\t0\t0\t\t\t0\t\t\t%s\t\t\t0\n' "$rel" "$module" "$reach_list" >>"$summary"
        continue
    fi
    status=$(read_result "$result" status)
    verdict=$(read_result "$result" verdict)
    generated=$(read_result "$result" generated)
    distinct=$(read_result "$result" distinct)
    depth=$(read_result "$result" depth)
    time_s=$(read_result "$result" time_s)
    violated=$(read_result "$result" violated)
    temporal=$(read_result "$result" temporal)
    deadlock=$(read_result "$result" deadlock)
    # parse_tlc_log 用 "-" 表示空列表。
    if [ "$violated" = "-" ]; then violated=""; fi
    if [ "$temporal" = "-" ]; then temporal=""; fi
    actual=$(printf '%s\n%s\n' "$violated" "$temporal" | tr ',' '\n' | awk 'NF' | sort_words)
    if [ "$deadlock" = 1 ]; then
        actual="$(printf '%s Deadlock\n' "$actual" | sort_words)"
    fi
    # 可达遍：列出的 Reach_* 必须全部作为违反出现。
    reach_status=none
    reach_hit=""
    reach_miss="$reach_list"
    if [ -f "$dir.reach/result.tsv" ]; then
        reach_status=$(read_result "$dir.reach/result.tsv" status)
        rviolated=$(read_result "$dir.reach/result.tsv" violated)
        if [ "$rviolated" = "-" ]; then rviolated=""; fi
        reach_hit=$(printf '%s\n' "$rviolated" | tr ',' '\n' | awk 'NF' | sort_words)
        reach_miss=$(comm -23 <(printf '%s\n' "$reach_list" | tr ' ' '\n' | awk 'NF') <(printf '%s\n' "$reach_hit" | tr ' ' '\n' | awk 'NF') | sort_words)
    fi
    ok=1
    if [ "$status" = deadlock ]; then
        case " $expected " in
            *" Deadlock "*) ;;
            *) ok=0 ;;
        esac
    elif [ "$status" != complete ]; then
        ok=0
    fi
    if [ -n "$reach_miss" ] || [ "$actual" != "$expected" ]; then
        ok=0
    fi
    if [ -n "$reach_list" ] && [ "$reach_status" != complete ]; then
        ok=0
    fi
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
        "$rel" "$module" "$status" "$verdict" "$generated" "$distinct" "$depth" "$time_s" \
        "$violated" "$temporal" "$deadlock" "$reach_status" "$reach_hit" "$reach_miss" "$expected" "$actual" "$ok" >>"$summary"
done
printf 'summary: %s\n' "$summary" >&2
