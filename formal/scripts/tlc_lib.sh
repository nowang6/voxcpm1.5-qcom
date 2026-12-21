#!/usr/bin/env bash
# tlc_lib.sh —— formal/scripts 公共函数：定位 tla2tools.jar、拼 JVM 参数、解析 TLC 输出。
# 只被同目录脚本 source，不单独执行。
set -euo pipefail

FORMAL_ROOT=${FORMAL_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}
# tla2tools.jar 放仓库外（根 .gitignore 未忽略 *.jar）。版本与哈希固定，升级时三者同改。
TLA2TOOLS=${TLA2TOOLS:-"$HOME/.local/share/tlaplus/tla2tools-1.8.0.jar"}
TLA2TOOLS_URL=${TLA2TOOLS_URL:-https://github.com/tlaplus/tlaplus/releases/download/v1.8.0/tla2tools.jar}
TLA2TOOLS_VERSION=${TLA2TOOLS_VERSION:-1.8.0}
# 由 fetch_tools.sh 首次下载后核对写入；为空时跳过校验（仅限本地已有 jar 的开发场景）。
TLA2TOOLS_SHA256=${TLA2TOOLS_SHA256-b6cd3c359d6b9f5ee8af6699fb8e0e87606cbbff644954fbe79fd8f4b68da6f7}
JAVA_BIN=${JAVA_BIN:-java}
JAVA_OPTS=${JAVA_OPTS:--XX:+UseParallelGC -Xmx8g}
TLC_WORKERS=${TLC_WORKERS:-auto}
TLC_TIMEOUT=${TLC_TIMEOUT:-900}

# 用户模块查找顺序：运行目录 → -DTLA-Library 路径 → 标准模块。
# 规格分布在 tla/common、tla/p0、tla/p1，运行目录在 out/ 下，所以必须传 -DTLA-Library。
tla_library_path() {
    local d out=""
    for d in common p0 p1 mutations; do
        if [ -d "$FORMAL_ROOT/tla/$d" ]; then
            out=${out:+$out:}$FORMAL_ROOT/tla/$d
        fi
    done
    printf '%s' "$out"
}

java_opts_arr() {
    read -r -a opts <<<"$JAVA_OPTS"
    printf '%s\n' "${opts[@]}"
}

# 解析 TLC 日志为一行 TSV：verdict generated distinct depth time_s violated temporal deadlock。
# verdict ∈ pass | violations | incomplete。violated/temporal 为去重后的性质名（逗号分隔）。
# 注意：-continue 下 TLC 对每个违反状态各打印一条轨迹，且末尾仍打印 "No error has been found"，
# 退出码也为 0，因此只能以 "Error: ..." 行为据。
parse_tlc_log() {
    awk '
        function dur_s(d,   s) {
            s = 0
            if (match(d, /[0-9]+h/)) s += substr(d, RSTART, RLENGTH - 1) * 3600
            if (match(d, /[0-9]+m/)) s += substr(d, RSTART, RLENGTH - 1) * 60
            if (match(d, /[0-9]+s/)) s += substr(d, RSTART, RLENGTH - 1)
            return s
        }
        /^[0-9]+ states generated, [0-9]+ distinct states found/ { gen = $1; dis = $4 }
        /^The depth of the complete state graph search is/ { depth = $10; sub(/\./, "", depth) }
        /^Finished in / { dur = $3 }
        /^Error: Invariant [A-Za-z0-9_]+ is violated\./ {
            if (!seen_inv[$3]++) viol = viol (viol ? "," : "") $3
        }
        /^Error: Temporal propert(y|ies) / {
            # 单数 "Temporal property VL04 was violated." 或复数 "Temporal properties VL01 and VL02 were violated."
            for (i = 4; i <= NF; i++) {
                t = $i; gsub(/\./, "", t)
                if (t ~ /^[A-Za-z][A-Za-z0-9_]*$/ && t != "and" && t != "was" && t != "were" && t != "violated") {
                    if (!seen_tmp[t]++) tmp = tmp (tmp ? "," : "") t
                }
            }
        }
        /^(Error: )?Deadlock reached\./ { dl = 1 }
        END {
            verdict = (viol == "" && tmp == "" && !dl) ? "pass" : "violations"
            printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n", verdict, gen + 0, dis + 0, depth + 0, dur_s(dur), (viol == "" ? "-" : viol), (tmp == "" ? "-" : tmp), dl + 0
        }
    ' "$1"
}

# 从日志提取 TLC 版本行（如 "TLC2 Version 2026.12.16.022133 (rev: 7c00e6c)"）。
tlc_version_line() {
    grep -m1 '^TLC2 Version' "$1" || true
}

# 从 cfg 读取一条元数据：read_cfg_meta <cfg> <key>（module / expect / expect-violation）。
read_cfg_meta() {
    awk -v key="$2" '
        $1 == "\\*" && $2 == key ":" {
            $1 = ""; $2 = ""
            sub(/^[ \t]+/, "")
            print
            exit
        }
    ' "$1"
}
