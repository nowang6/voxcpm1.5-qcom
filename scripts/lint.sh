#!/usr/bin/env bash
# scripts/lint.sh —— 仓库统一的提交前检查。由 .pre-commit-config.yaml 在 git commit 时调用，也可手动运行。
#
#   bash scripts/lint.sh             只检查暂存区文件（提交钩子的行为）
#   bash scripts/lint.sh --all       检查全部首方文件（已跟踪 + 未跟踪，不含被 .gitignore 忽略的）
#   bash scripts/lint.sh --strict    缺少工具（ruff / clang-format / shellcheck）视为失败，而不是跳过
#   bash scripts/lint.sh --verbose   逐项列出通过项
#
# 检查项：
#   ruff        Python 静态检查（规则见 ruff.toml）
#   format      C++ 格式，增量生效：只强制「本次新增的文件」和「在 HEAD 中已符合 .clang-format 的文件」，
#               不因触碰旧文件而触发大面积重排；把旧文件纳入管辖的方法是单独提交一次 clang-format -i
#   sh 静态检查  shell 脚本用 shellcheck，warning 及以上级别
#   whitespace  暂存 diff 中的行尾空白 / 冲突标记
#   guards      项目硬约束（出处见 根目录 AGENTS.md）：
#     G1  vendored ggml 改动拦截
#     G2  两棵 vendored ggml 的 Q4_0/Q8_0 核心实现逐字节一致（L2 对拍可归因的前提）
#     G3  cmake 必带开关：quantization 必须 GGML_OPENMP=OFF；Android 交叉必须带 GGML_CPU_ARM_ARCH
#     G4  QCS8550 运行配方：taskset -c 5-7（或掩码 e0）+ OMP_NUM_THREADS=3，tts-bin 必须 --backend cpu --threads 3
#     G5  shell 脚本必须显式声明 strict 模式：set -euo pipefail；有意不用 -e 的须写 `# lint: no-set-e: 原因`

# lint: no-set-e: 本脚本逐项汇总失败原因后再统一返回非零，不能让第一条失败终止后续检查
set -uo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd) || exit 1
cd "$ROOT" || exit 1

MODE=staged
STRICT=0
VERBOSE=0
for a in "$@"; do
    case "$a" in
        --all) MODE=all ;;
        --strict) STRICT=1 ;;
        --verbose) VERBOSE=1 ;;
        -h|--help) sed -n '2,/^$/p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "未知参数: $a（--help 查看用法）" >&2; exit 2 ;;
    esac
done

# vendored 代码、虚拟环境、构建目录不属于首方代码，一律不检查
EXCLUDED_RE='(^|/)third_party/|^cfg-distill/voxcpm/|(^|/)\.venv/|(^|/)build[^/]*/'
CXX_RE='\.(c|cc|cpp|cxx|h|hh|hpp|hxx)$'
TXT_RE='\.(sh|py|md|tmpl|txt)$'

FAILED=0
fail() { FAILED=1; echo "  FAIL  $*" >&2; }
ok() { [[ $VERBOSE == 1 ]] && echo "  ok    $*"; return 0; }
skip() {
    if [[ $STRICT == 1 ]]; then fail "$*（--strict 下缺少工具视为失败）"
    else echo "  SKIP  $*"; fi
}
tool() { command -v "$1" >/dev/null 2>&1; }
is_excluded() { [[ $1 =~ $EXCLUDED_RE ]]; }

# ---------------------------------------------------------------- 文件清单
git rev-parse --git-dir >/dev/null 2>&1 || { echo "不在 git 仓库内，无法确定检查范围" >&2; exit 2; }

PY=() CXX=() SH=() TXT=()
if [[ $MODE == staged ]]; then
    while IFS=$'\t' read -r _st f; do
        is_excluded "$f" && continue
        [[ $f =~ $CXX_RE ]] && CXX+=("$f")
        [[ $f =~ \.py$ ]] && PY+=("$f")
        [[ $f =~ \.sh$ ]] && SH+=("$f")
        [[ $f =~ $TXT_RE ]] && TXT+=("$f")
    done < <(git diff --cached --name-status --no-renames --diff-filter=ACMR)
    CHANGED=()
    mapfile -t CHANGED < <(git diff --cached --name-only --no-renames --diff-filter=ACMR)
else
    while IFS= read -r f; do
        [[ -f $f ]] || continue  # ls-files 也会列出工作区中已删除的跟踪文件
        is_excluded "$f" && continue
        [[ $f =~ $CXX_RE ]] && CXX+=("$f")
        [[ $f =~ \.py$ ]] && PY+=("$f")
        [[ $f =~ \.sh$ ]] && SH+=("$f")
        [[ $f =~ $TXT_RE ]] && TXT+=("$f")
    done < <(git ls-files -co --exclude-standard)
    CHANGED=("${PY[@]}" "${CXX[@]}" "${SH[@]}" "${TXT[@]}")
fi

# ---------------------------------------------------------------- ruff
echo "[ruff]"
if ! tool ruff; then
    skip "未安装 ruff（uv tool install ruff）"
elif [[ $MODE == all ]]; then
    ruff check . && ok "全部首方 Python" || FAILED=1
elif [[ ${#PY[@]} -gt 0 ]]; then
    ruff check --force-exclude --output-format concise "${PY[@]}" && ok "${#PY[@]} 个 Python 文件" || FAILED=1
else
    echo "  (没有暂存 Python 文件)"
fi

# ---------------------------------------------------------------- clang-format（增量）
echo "[format]"
fmt_clean() { clang-format --style=file "$1" 2>/dev/null | cmp -s - "$1"; }
head_clean() {
    git show "HEAD:$1" 2>/dev/null | clang-format --style=file --assume-filename="$1" 2>/dev/null \
        | cmp -s - <(git show "HEAD:$1" 2>/dev/null)
}
if ! tool clang-format; then
    skip "未安装 clang-format（uv tool install clang-format）"
elif [[ ${#CXX[@]} -gt 0 ]]; then
    legacy=0
    for f in "${CXX[@]}"; do
        # --all 模式下只看相对 HEAD 有改动或尚未入库的文件；与 HEAD 一致的文件无需重复检查
        [[ $MODE == all ]] && git ls-files --error-unmatch "$f" >/dev/null 2>&1 \
            && git diff --quiet HEAD -- "$f" && continue
        if ! git cat-file -e "HEAD:$f" 2>/dev/null || head_clean "$f"; then
            fmt_clean "$f" && ok "format $f" \
                || fail "format  $f 不符合 .clang-format（修复：clang-format -i \"$f\"）"
        else
            legacy=$((legacy + 1))
        fi
    done
    echo "  ${#CXX[@]} 个 C/C++ 文件：已纳入格式管辖的均通过；$legacy 个存量文件尚未纳入（不重排）"
else
    echo "  (没有 C/C++ 文件)"
fi

# ---------------------------------------------------------------- shellcheck
echo "[shellcheck]"
if ! tool shellcheck; then
    skip "未安装 shellcheck（uv tool install shellcheck-py）"
elif [[ ${#SH[@]} -gt 0 ]]; then
    # 只看 warning 及以上：info/style 级里大量是有意的写法（设备端变量展开、列表分词等）
    shellcheck -x -S warning "${SH[@]}" && ok "${#SH[@]} 个 shell 脚本" || FAILED=1
else
    echo "  (没有 shell 脚本)"
fi

# ---------------------------------------------------------------- 空白 / 冲突标记
echo "[whitespace]"
# 与上面的 ruff / format / shellcheck 一致：third_party 是上游 vendored 源码，
# 不属于首方代码，不做行尾空白与冲突标记检查（上游自带空白，修改会污染 vendored 树）。
WP_PATHS=(-- . ':(exclude,glob)**/third_party/**' ':(exclude)cfg-distill/voxcpm/**')
if [[ $MODE == staged ]]; then
    git diff --cached --check "${WP_PATHS[@]}" && ok "暂存 diff 无行尾空白/冲突标记" || FAILED=1
else
    git diff --check HEAD -- "${WP_PATHS[@]}" && ok "工作区 diff 无行尾空白/冲突标记" || FAILED=1
fi

# ---------------------------------------------------------------- 项目守卫
echo "[guards]"
GGML_Q=quantization/third_party/ggml
GGML_I=inference/third_party/ggml
VENDORED_RE='^(inference|quantization)/third_party/ggml/'

# G1 vendored ggml 改动拦截
g_vendored() {
    local hits=()
    local f
    if [[ $MODE == staged ]]; then
        for f in "${CHANGED[@]}"; do [[ $f =~ $VENDORED_RE ]] && hits+=("$f"); done
    else
        while IFS= read -r f; do [[ $f =~ $VENDORED_RE ]] && hits+=("$f"); done < <(git status --porcelain | cut -c4-)
    fi
    if ((${#hits[@]} == 0)); then ok "G1 vendored ggml 无改动"; return 0; fi
    if [[ ${VOXCPM_ALLOW_VENDORED_EDIT:-0} == 1 ]]; then
        echo "  NOTE  G1 vendored ggml 有改动（已由 VOXCPM_ALLOW_VENDORED_EDIT=1 放行）：${hits[*]}"
        return 0
    fi
    fail "G1 vendored ggml 被修改：${hits[*]}"
    echo "        两棵 vendored ggml（quantization 0.9.7 / inference 0.22.0）不可互换、勿单向同步。" >&2
    echo "        确属有意修改：VOXCPM_ALLOW_VENDORED_EDIT=1 提交，并在提交说明里写明原因与对拍结论。" >&2
    return 1
}

# 函数体提取：从定义行到配对的右花括号（跳过前向声明）；找不到返回 1
fn_body() {
    awk -v fn="$2" '
        !p && index($0, fn) && $0 ~ ("^[A-Za-z_][^;#]*[ \t*]" fn "[ \t]*\\(") { p = 1; buf = ""; depth = 0; seen = 0 }
        p {
            buf = buf $0 "\n"
            if (!seen) {
                if (index($0, ";") && !index($0, "{")) { p = 0; next }
                if (index($0, "{")) seen = 1
            }
            line = $0
            depth += gsub(/\{/, "{", line) - gsub(/\}/, "}", line)
            if (seen && depth <= 0) { printf "%s", buf; found = 1; exit }
        }
        END { exit found ? 0 : 1 }' "$1"
}

# 结构体提取：} name; 之前最近的 typedef struct { 起
struct_body() {
    local end start
    end=$(grep -n "^} *$2;" "$1" | head -1 | cut -d: -f1)
    [[ -n $end ]] || return 1
    start=$(head -n "$end" "$1" | grep -n '^typedef struct *{' | tail -1 | cut -d: -f1)
    [[ -n $start ]] || return 1
    sed -n "${start},${end}p" "$1"
}

# G2 两棵 ggml 的 Q4_0/Q8_0 核心实现逐字节一致
g_parity() {
    local bad=0 fns=(quantize_row_q4_0_ref quantize_row_q8_0_ref quantize_row_q4_0_impl quantize_q4_0 quantize_q8_0
                     dequantize_row_q4_0 dequantize_row_q8_0)
    local fn a b
    for fn in "${fns[@]}"; do
        a=$(fn_body "$GGML_Q/src/ggml-quants.c" "$fn") || { fail "G2 quantization ggml 中找不到 $fn 的定义"; bad=1; continue; }
        b=$(fn_body "$GGML_I/src/ggml-quants.c" "$fn") || { fail "G2 inference ggml 中找不到 $fn 的定义"; bad=1; continue; }
        [[ $a == "$b" ]] || { fail "G2 $fn 在两棵 vendored ggml 中不一致（L2 对拍将无法归因）"; bad=1; }
    done
    for fn in block_q4_0 block_q8_0; do
        a=$(struct_body "$GGML_Q/src/ggml-common.h" "$fn") || { fail "G2 quantization ggml 中找不到 $fn"; bad=1; continue; }
        b=$(struct_body "$GGML_I/src/ggml-common.h" "$fn") || { fail "G2 inference ggml 中找不到 $fn"; bad=1; continue; }
        [[ $a == "$b" ]] || { fail "G2 struct $fn 在两棵 vendored ggml 中不一致"; bad=1; }
    done
    [[ $bad == 0 ]] && ok "G2 Q4_0/Q8_0 核心：${#fns[@]} 个函数 + 2 个结构体逐字节一致"
    return $bad
}

# 反斜杠续行合并为逻辑行，输出「起始行号<TAB>逻辑行」
logical_lines() {
    awk '{
        if (cont) buf = buf $0
        else { buf = $0; start = NR }
        if (buf ~ /\\$/) { sub(/\\$/, "", buf); cont = 1 }
        else { print start "\t" buf; cont = 0; buf = "" }
    } END { if (cont) print start "\t" buf }' "$1"
}

# G3 + G4：cmake 开关与 QCS8550 运行配方
g_cmake_qcs() {
    local bad=0 f n ll in_quant
    local re_cd='(^|[^[:alnum:]_./-])cd[[:space:]]+'
    # 绑核到 CPU 5–7 的两种等价写法：-c 5-7 或掩码 e0 / 0xe0
    local re_pin='taskset[[:space:]]+(-c[[:space:]]+5-7|(0x)?e0)([[:space:]]|$)'
    local re_cd_quant="(${re_cd}[^[:space:]&|;\"']*quantization)"
    for f in "${TXT[@]}"; do
        [[ $f == quantization/* ]] && in_quant=1 || in_quant=0
        while IFS=$'\t' read -r n ll; do
            # 跟踪 cd：进入 quantization/ 后的 cmake 配置必须关 OpenMP
            if [[ $ll =~ $re_cd ]]; then
                [[ $ll =~ $re_cd_quant ]] && in_quant=1 || in_quant=0
            fi
            if [[ $ll == *cmake* ]]; then
                [[ $ll == *-DGGML_OPENMP=ON* ]] && { fail "G3 $f:$n 禁止 GGML_OPENMP=ON（本机 libomp 运行期加载失败）"; bad=1; }
                if [[ $in_quant == 1 && ($ll == *" -B "* || $ll == *" -S "* || $ll == *" -D "*) && $ll != *-DGGML_OPENMP=OFF* ]]; then
                    fail "G3 $f:$n quantization 的 cmake 配置必须带 -DGGML_OPENMP=OFF"
                    bad=1
                fi
                if [[ $ll == *android.toolchain.cmake* && ($ll == *" -B "* || $ll == *" -S "*) && $ll != *GGML_CPU_ARM_ARCH=armv8.6-a+dotprod+i8mm* ]]; then
                    fail "G3 $f:$n Android 交叉编译必须带 -DGGML_CPU_ARM_ARCH=armv8.6-a+dotprod+i8mm（NDK 基线静默丢 dotprod/I8MM）"
                    bad=1
                fi
            fi
            # 只看真正启动 tts-bin / voxcpm-prefill-forward 的命令行（名字后跟空白），不检查文档里的行文
            if [[ $ll =~ (tts-bin|voxcpm-prefill-forward)[[:space:]] ]]; then
                local on_board=0
                [[ $ll == *"ssh qu"* || $ll =~ $re_pin || $ll == *build-qcs8550* ]] && on_board=1
                [[ $on_board == 1 ]] || continue
                [[ $ll =~ $re_pin ]] || { fail "G4 $f:$n QCS8550 上必须用 taskset -c 5-7（或掩码 e0）启动，仅使用 CPU 5–7"; bad=1; }
                [[ $ll == *OMP_NUM_THREADS=3* ]] || { fail "G4 $f:$n QCS8550 上必须设置 OMP_NUM_THREADS=3"; bad=1; }
                [[ $ll == *tts-bin[[:space:]]* ]] || continue
                [[ $ll == *--backend\ cpu* ]] || { fail "G4 $f:$n tts-bin 必须显式传入 --backend cpu"; bad=1; }
                [[ $ll == *--threads\ 3* ]] || { fail "G4 $f:$n tts-bin 必须显式传入 --threads 3"; bad=1; }
            fi
        done < <(logical_lines "$f")
    done
    [[ $bad == 0 ]] && ok "G3/G4 cmake 开关与 QCS8550 运行配方：${#TXT[@]} 个文件无违规"
    return $bad
}

# G5 shell 脚本 strict 模式
g_shell_strict() {
    local bad=0 f
    for f in "${SH[@]}"; do
        grep -qE '^[[:space:]]*set +-[A-Za-z]*u' "$f" || { fail "G5 $f 缺少 set -u（未定义变量按空串处理会掩盖拼写错误）"; bad=1; }
        grep -qE '^[[:space:]]*set +(-[A-Za-z]+ +)*(-o +)?pipefail' "$f" || { fail "G5 $f 缺少 pipefail（管道中间命令失败会被吞掉）"; bad=1; }
        if ! grep -qE '^[[:space:]]*set +-[A-Za-z]*e' "$f"; then
            grep -qE '^[[:space:]]*# *lint: *no-set-e' "$f" \
                || { fail "G5 $f 缺少 set -e；若是有意不用（重试循环/自行管理退出码），在 set 行上方写 \`# lint: no-set-e: 原因\`"; bad=1; }
        fi
    done
    [[ $bad == 0 ]] && ok "G5 ${#SH[@]} 个 shell 脚本均已显式声明 strict 模式"
    return $bad
}

g_vendored || FAILED=1
g_parity || FAILED=1
g_cmake_qcs || FAILED=1
g_shell_strict || FAILED=1

echo
if [[ $FAILED == 0 ]]; then
    echo "lint: 全部通过（模式：$MODE）"
else
    echo "lint: 存在未通过项，见上方 FAIL" >&2
fi
exit $FAILED
