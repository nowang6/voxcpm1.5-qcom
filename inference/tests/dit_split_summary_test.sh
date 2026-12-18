#!/usr/bin/env bash
set -euo pipefail
summary=$(dirname "$0")/../scripts/dit_split_summary.sh
dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT

for arm in off even auto; do
    pin=1
    if [[ $arm == off ]]; then pin=0; fi
    for len in short long; do
        mkdir "$dir/$arm-$len"
        for r in 1 2; do
            base="$dir/$arm-$len/run$r"
            echo wav > "$base.wav"
            {
                echo "[perf] 耗时明细 | prefill 10 ms | decoder(AR+VAE) $((90*r)) ms"
                echo "[audio] output_s=1"
                echo "[dit per-frame] n=$((r*10)) min=1 p50=$r mean=$((r+1)) max=$((r+3)) ms"
                echo "[dit-split] mode=$arm pin_requested=$pin shapes=4"
                for m in 128 256 512 1024; do
                    if [[ $arm == auto ]]; then
                        echo "[dit-split] k=1024 m=$m nth=3 加权 bounds=0,30,60,$m samples=8+8 cpu=5,6,7"
                    else
                        echo "[dit-split] k=1024 m=$m nth=未定 均分（模式 $arm）"
                    fi
                done
            } > "$base.log"
        done
    done
done
bash "$summary" "$dir" 2
grep -q '1.5 2.50 4.5（15）' "$dir/summary.txt"
sed -i '/dit per-frame/d' "$dir/off-short/run1.log"
sed -i 's/ 加权 bounds=/ 均分（样本不足） /' "$dir/auto-long/run2.log"
: > "$dir/even-short/run1.log"
if bash "$summary" "$dir" 2; then exit 1; fi
[[ $(wc -l < "$dir/runs.txt") == 9 && $(wc -l < "$dir/wav.sha256") == 12 ]]
grep -q 'auto long run2' "$dir/summary.txt"
grep -q 'off short run1' "$dir/summary.txt"
grep -q 'even short run1' "$dir/summary.txt"
