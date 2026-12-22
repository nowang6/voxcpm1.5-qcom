#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
integration=OFF
label='^(unit|graph)$'
case "${1:-}" in
    --integration) integration=ON; label='^integration$' ;;
    --all) integration=ON; label='^(unit|graph|integration)$' ;;
    '') ;;
    *) echo "用法: $0 [--integration|--all]" >&2; exit 2 ;;
esac
if (( $# > 1 )); then echo "只能指定一个测试模式" >&2; exit 2; fi

cmake -S . -B build-host -DCMAKE_BUILD_TYPE=Release \
    -DVOXCPM_BUILD_TESTS=ON -DVOXCPM_BUILD_INTEGRATION_TESTS="$integration"
cmake --build build-host --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-$(nproc)}"
ctest --test-dir build-host -L "$label" --no-tests=error --output-on-failure
