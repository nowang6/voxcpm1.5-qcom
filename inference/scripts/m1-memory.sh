#!/usr/bin/env bash
# 仅在 Linux 主机用额外探针构建两份 tts-bin，复用本轮 Release 库。探针不进入部署构建。
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/lib/m1.sh
m1_profile qcs8550 R0
: "${model:?}"
m1_digest
export VOXCPM_DIT_MATMUL9=off VOXCPM_DIT_ROW_SPLIT=off
out=$(mktemp -d "$PWD/../assets/out/memory-XXXXXXXX")
echo "$out"
for version in before after; do
    src=$out/$version
    mkdir -p "$src"
    cp -r tts tts.cpp io_utils.h op_profiler.h "$src/"
    if [[ $version == before ]]; then
        for f in tts.cpp tts/tts_engine.cpp tts/tts_engine.h tts/tts_cli.h; do
            git show "b5a5d7f900a276e4adb768873f7452468e02955e:inference/$f" >"$src/$f"
        done
    fi
    cat >"$src/probe.h" <<'CPP'
#include <atomic>
#include <malloc.h>
#include <new>
static std::atomic<size_t> allocations{0};
void* operator new(size_t bytes) {
    ++allocations;
    if (void* p = malloc(bytes ? bytes : 1)) return p;
    throw std::bad_alloc();
}
void operator delete(void* p) noexcept { free(p); }
void operator delete(void* p, size_t) noexcept { free(p); }
CPP
    # 串行生成时在相同的每帧边界取样。堆统计包含 glibc 仍视为在用的缓存。
    sed -i '/^#include "tts_engine.h"/a #include "../probe.h"
        /prefix_cond_ = latent_host;/a\
        const auto heap = mallinfo2();\
        std::fprintf(stderr, "MEM,%d,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu\\n",i,allocations.load(),heap.uordblks+heap.hblkhd,patches_.size(),wav_out_.capacity(),processed_wav_.capacity(),processed_chunk_.capacity(),dit_ms_.capacity(),backend_->compute_buffer_size());' "$src/tts/tts_engine.cpp"
    clang++ -O3 -std=gnu++17 -DVOXCPM_DEFAULT_MODEL="\"$model\"" -DGGML_BACKEND_SHARED -DGGML_SHARED -DGGML_USE_CPU \
        -I. -Iinclude -Ithird_party/ggml/include -Ithird_party/sonic "$src/tts.cpp" "$src/tts/tts_engine.cpp" \
        build-host/libvoxcpm{,-audio}.a -Lbuild-host/ggml/src -Wl,-rpath,"$PWD/build-host/ggml/src" \
        -lggml -lggml-cpu -lggml-base build-host/libvoxcpm-sonic.a -o "$src/tts-bin"
done
for mode in before after stream; do
    bin=$out/$mode/tts-bin
    dest=(--out "$out/$mode.wav")
    if [[ $mode == stream ]]; then
        bin=$out/after/tts-bin
        dest=(--pcm-f32 "$out/stream.f32")
    fi
    "$bin" --backend cpu --threads 3 --model "$model" --timesteps 10 --cfg 2.0 --seed 42 \
        --prompt-feat ../assets/out/zero_shot_prompt_feat.npz --prompt-text "$(cat ../assets/zero_shot_prompt.txt)" \
        --text '你好，欢迎体验端侧语音合成。今天我们一起了解声音是怎样产生的。' \
        --min-len 120 --max-frames 120 --enable-time-stretch --tempo 0.85 "${dest[@]}" >"$out/$mode.log" 2>&1
    echo 'tag,patch,new_calls,heap_bytes,history,wav,processed,sonic,timing,arena' >"$out/$mode.csv"
    grep '^MEM,' "$out/$mode.log" >>"$out/$mode.csv"
    test "$(wc -l <"$out/$mode.csv")" -eq 121
done
cmp "$out/before.wav" "$out/after.wav"
