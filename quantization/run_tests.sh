#!/usr/bin/env bash
# 快速单元测试入口：C++（CTest）、Python 单测、微型 GGUF 集成测试。
#
# 不依赖真实权重、assets/mock/ 与设备；与本项目的 L0～L4 数值验收分开报告，
# 快速测试通过不改变模型验收结论。
#
# 用法（在 quantization/ 下）:
#   ./run_tests.sh                       # 三组全部
#   ./run_tests.sh --cpp --python        # 只跑指定组（可组合）
#   ./run_tests.sh --build               # 先配置并构建（含测试），再运行
# 环境：QUANTIZE_BIN 覆盖 quantize 路径（默认 build/quantize）；
#       VENV_DIR 覆盖 model-export 的 uv 环境路径。
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="$ROOT/build"
VENV_DIR="${VENV_DIR:-$ROOT/../model-export/.venv}"
export QUANTIZE_BIN="${QUANTIZE_BIN:-$BUILD_DIR/quantize}"

CONFIGURE_CMD="cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DGGML_OPENMP=OFF -DBUILD_TESTING=ON"

RUN_CPP=1
RUN_PYTHON=1
RUN_INTEGRATION=1
DO_BUILD=0
SELECTION=()
for arg in "$@"; do
    case "$arg" in
        --cpp|--python|--integration) SELECTION+=("$arg") ;;
        --build) DO_BUILD=1 ;;
        -h|--help) sed -n '2,12p' "${BASH_SOURCE[0]}"; exit 0 ;;
        *) echo "run_tests: 未知参数 $arg（可用 --cpp --python --integration --build）" >&2; exit 2 ;;
    esac
done
if ((${#SELECTION[@]})); then
    RUN_CPP=0
    RUN_PYTHON=0
    RUN_INTEGRATION=0
    for sel in "${SELECTION[@]}"; do
        case "$sel" in
            --cpp) RUN_CPP=1 ;;
            --python) RUN_PYTHON=1 ;;
            --integration) RUN_INTEGRATION=1 ;;
        esac
    done
fi

FAILED=()
timed() {
    # 用法：timed 名称 命令...；打印耗时，失败时返回非零
    local label="$1"
    shift
    local start=$SECONDS
    if "$@"; then
        printf '[run_tests] %s 通过（%ds）\n' "$label" $((SECONDS - start))
    else
        printf '[run_tests] %s 失败（%ds）\n' "$label" $((SECONDS - start))
        FAILED+=("$label")
    fi
}

if [[ $DO_BUILD == 1 ]]; then
    echo "[run_tests] 配置并构建（含测试）：$CONFIGURE_CMD"
    (cd "$ROOT" && cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DGGML_OPENMP=OFF -DBUILD_TESTING=ON \
        && cmake --build build -j"$(nproc)")
fi

# ---- C++：CTest ----
if [[ $RUN_CPP == 1 ]]; then
    if [[ ! -f "$BUILD_DIR/tests/CTestTestfile.cmake" ]]; then
        echo "run_tests: 缺少测试构建。先执行: $CONFIGURE_CMD && cmake --build build -j\$(nproc)" >&2
        exit 1
    fi
    n_tests="$(cd "$BUILD_DIR" && ctest -N | grep -c 'Test *#')" || true
    if [[ "$n_tests" -eq 0 ]]; then
        echo "run_tests: CTest 发现 0 个测试" >&2
        exit 1
    fi
    echo "[run_tests] CTest 共 $n_tests 项"
    timed "C++ (ctest)" bash -c "cd '$BUILD_DIR' && ctest --output-on-failure"
fi

# ---- Python：单测 + 集成（model-export 的 uv 环境） ----
if [[ $RUN_PYTHON == 1 || $RUN_INTEGRATION == 1 ]]; then
    PY="$VENV_DIR/bin/python"
    if [[ ! -x "$PY" ]]; then
        echo "run_tests: 缺少 $VENV_DIR（model-export 的 uv 环境，见 ../model-export/README.md）" >&2
        exit 1
    fi
fi
run_python_group() (
    # 失败或发现 0 个测试时返回非零（由 timed 统一记入 FAILED）
    local dir="$1"
    local log
    log="$(mktemp)" || return 1
    trap 'rm -f -- "$log"' EXIT
    # unittest 写 stderr；合并后 tee 到终端，用日志判定"零个测试"
    if ! "$PY" -m unittest discover -s "$dir" -v 2>&1 | tee "$log"; then
        return 1
    fi
    if grep -qE '^Ran 0 tests' "$log"; then
        echo "run_tests: $dir 发现 0 个测试" >&2
        return 1
    fi
    return 0
)

if [[ $RUN_PYTHON == 1 ]]; then
    echo "[run_tests] Python 单测 tests/python"
    timed "Python 单测" run_python_group "$ROOT/tests/python"
fi
if [[ $RUN_INTEGRATION == 1 ]]; then
    if [[ ! -x "$QUANTIZE_BIN" ]]; then
        echo "run_tests: 缺少 $QUANTIZE_BIN；先构建（$CONFIGURE_CMD）或设置 QUANTIZE_BIN" >&2
        exit 1
    fi
    echo "[run_tests] 集成测试 tests/integration（CLI: $QUANTIZE_BIN）"
    timed "集成测试" run_python_group "$ROOT/tests/integration"
fi

if ((${#FAILED[@]})); then
    echo "[run_tests] 失败：${FAILED[*]}" >&2
    exit 1
fi
echo "[run_tests] 快速测试全部通过。此结果不替代本项目的 L0～L4 数值验收，不改变模型验收结论。"
