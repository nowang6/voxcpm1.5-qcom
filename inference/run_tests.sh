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
if [[ ${1:-} != --integration && $(uname -m) == x86_64 ]]; then
    if command -v aarch64-linux-gnu-g++ >/dev/null &&
       { command -v qemu-aarch64 >/dev/null || command -v qemu-aarch64-static >/dev/null; }; then
        bash tests/vae_lane_arm_test.sh
    else
        echo 'SKIP ARM lane SDOT，需 aarch64-linux-gnu-g++ 和 qemu-aarch64 或 qemu-aarch64-static'
    fi
fi
