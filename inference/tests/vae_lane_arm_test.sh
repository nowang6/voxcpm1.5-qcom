#!/usr/bin/env bash
# 在 x86 Linux 上编译并实际执行 ARM 分支，禁止把回退当成覆盖。
set -euo pipefail
cd "$(dirname "$0")/.."
qemu=$(command -v qemu-aarch64 || command -v qemu-aarch64-static)
build="build-lane-arm"
cmake -S . -B "$build" -DCMAKE_BUILD_TYPE=Release -DVOXCPM_BUILD_TESTS=ON \
  -DCMAKE_SYSTEM_NAME=Linux -DCMAKE_SYSTEM_PROCESSOR=aarch64 \
  -DCMAKE_C_COMPILER=aarch64-linux-gnu-gcc -DCMAKE_CXX_COMPILER=aarch64-linux-gnu-g++ \
  -DGGML_CPU_ARM_ARCH=armv8.6-a+dotprod+i8mm
cmake --build "$build" --target vae-repack-test --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-$(nproc)}"
"$qemu" -cpu max -L /usr/aarch64-linux-gnu -E LD_LIBRARY_PATH="$PWD/$build/ggml/src" \
  "$build/examples/vae-repack-test" 2>&1 | tee "$build/lane.log"
grep -q 'vae_q8_sdot K=.* lane=1$' "$build/lane.log"
