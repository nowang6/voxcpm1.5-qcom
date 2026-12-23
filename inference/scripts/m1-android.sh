#!/usr/bin/env bash
# shellcheck disable=SC2154
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/lib/m1.sh
source scripts/lib/acceptance.sh
m1_profile sm6650 R0
m1_digest
profile_binaries
out=$(mktemp -d ../assets/out/m1-android-XXXXXXXX)
dev=/data/local/tmp/voxcpm-mp/${out##*/}
echo "$out $dev"
adb shell "mkdir -p /data/local/tmp/voxcpm-mp && mkdir $dev && cd $dev && mkdir bin lib model input results"
adb shell 'taskset e0 sh -c "grep Cpus_allowed_list /proc/self/status; grep -m1 Features /proc/cpuinfo"' >"$out/cpu"
grep -Eq 'Cpus_allowed_list:[[:space:]]+5-7$' "$out/cpu"
for feature in asimddp asimdfhm i8mm; do grep -qw "$feature" "$out/cpu"; done
pull_results() {
    adb pull "$dev/results/." "$out/"
}
trap pull_results EXIT
mkdir "$out/input"
cp tests/m1-pairs.tsv "$out/input/pairs.tsv"
cp ../assets/{zero_shot_prompt.txt,out/zero_shot_prompt_feat.npz} scripts/m1-workload.sh scripts/m1-pressure.sh "$out/input/"
while IFS=$'\t' read -r lang uid _; do
    cp "../eval/data/prompt_feats/$lang/$uid.npz" "$out/input/$lang-$uid.npz"
done <tests/m1-pairs.tsv
push_set() {
    local dest=$1 file
    shift
    adb push "$@" "$dev/$dest/"
    for file; do echo "$(sha256sum "$file" | cut -d' ' -f1)  $dest/${file##*/}"; done >>"$out/checksums"
}
push_set bin "${binaries[@]/#/build-android/examples/}"
push_set lib build-android/ggml/src/libggml*.so "$HOME/android-ndk-r27d/toolchains/llvm/prebuilt/linux-x86_64/lib/clang/18/lib/linux/aarch64/libomp.so"
push_set model "$model" ../models/voxcpm-tokenizer.gguf
push_set input "$out"/input/*
adb push ../assets/mock "$dev/"
(cd ../assets && find -L mock -type f -print0 | xargs -0 sha256sum) >>"$out/checksums"
adb push "$out/checksums" "$dev/"
adb shell "cd $dev && chmod +x bin/* && sha256sum -c checksums" >"$out/deploy.log"
base="cd $dev && export LD_LIBRARY_PATH=lib OMP_NUM_THREADS=3"
for test in dit-matmul9 feat-matmul5 prefill-audio-only repack-only prefill-matmul vae-repack; do
    adb shell "$base && taskset e0 bin/$test-test full" >"$out/$test.log" 2>&1
done
for lane in off on; do
    adb shell "$base && VOXCPM_VAE_Q8_LANE=$lane taskset e0 bin/vae-stream-kernel-test model/$CFG_DEPLOY" >"$out/vae-$lane.log" 2>&1
done
check_sdot "$out/vae-on.log" 1 40
for profile in R0 AB P1D; do
    m1_profile sm6650 "$profile"
    folder=$out/$profile
    mkdir "$folder"
    profile_env >"$folder/config.txt"
    prefix="$base $(paste -sd' ' "$folder/config.txt") && mkdir -p results/$profile &&"
    r=results/$profile
    pin='taskset e0'
    adb shell "$prefix VOXCPM_PREFILL_DUMP=$r/dump $pin bin/voxcpm-prefill-forward --threads 3 --model model/$CFG_DEPLOY --mock-dir mock --qc $VOXCPM_PREFILL_QC" >"$folder/l2.log" 2>&1
    tts="$pin bin/tts-bin --backend cpu --threads 3 --timesteps 10 --cfg 2.0 --model model/$CFG_DEPLOY --tokenizer model/voxcpm-tokenizer.gguf"
    adb shell "$prefix VOXCPM_PIPELINE_TRACE=$r/l4.csv $tts --prompt-feat mock/prefill.npz --manifest mock/manifest.json --x0-dir mock/captures --reference mock/reference.wav --out $r/l4.wav" >"$folder/l4.log" 2>&1
    check_l4 "$folder/l4.log"
    m1_check_even "$folder/l4.log"
    adb shell "$prefix $pin bin/voxcpm-dit-replay model/$CFG_DEPLOY ${QAT_FULL_REF#assets/} $r/open.f32 >$r/open.csv" >"$folder/open.log" 2>&1
    grep -F 'q8_copy=21 q8_to_q4=0 f16_to_q4=0 f16_to_q8=0' "$folder/open.log"
    adb pull "$dev/$r/." "$folder/"
    frames=$(awk -F'[:,]' '/"num_frames"/{print $2+0;exit}' ../assets/mock/manifest.json)
    test "$frames" -gt 0
    test "$(stat -c %s "$folder/open.f32")" -eq "$((frames*64*4*4))"
    od -An -v -tf4 "$folder/open.f32" | awk 'tolower($0) ~ /nan|inf/ {bad=1} END {exit bad}'
    awk -F, -v n="$frames" 'NR==1 {next}
        $1!=NR-2 || tolower($0) ~ /nan|inf/ {exit 1}
        END {if (NR!=n+1) exit 1}' "$folder/open.csv"
    count=$(sed -n 's/.*帧数=\([0-9]*\) stop=1.*/\1/p' "$folder/l4.log")
    test "$(wc -l <"$folder/l4.csv.frames.csv")" -eq "$((count+1))"
    cut -d, -f1,2 "$folder/l4.csv.frames.csv" >"$folder/l4.hash"
    for item in dump l4.hash l4.wav open.csv open.f32; do
        test -s "$folder/$item"
        cmp "$out/R0/$item" "$folder/$item"
    done
    adb shell "$prefix $tts --prompt-feat input/zero_shot_prompt_feat.npz --prompt-text \"\$(cat input/zero_shot_prompt.txt)\" --text '你好，欢迎体验 VoxCPM 语音合成模型。' --seed 42 --enable-time-stretch --tempo 0.85 --out $r/short.wav" >"$folder/short.log" 2>&1
    grep -F 'stop=1' "$folder/short.log"
    check_paths "$folder/short.log" 58
    adb pull "$dev/$r/short.wav" "$folder/"
    cmp "$out/R0/short.wav" "$folder/short.wav"
done
# 先显式回退到 R0，再重放同一短句。
adb shell "$base $(paste -sd' ' "$out/R0/config.txt") && $tts --prompt-feat input/zero_shot_prompt_feat.npz --prompt-text \"\$(cat input/zero_shot_prompt.txt)\" --text '你好，欢迎体验 VoxCPM 语音合成模型。' --seed 42 --enable-time-stretch --tempo 0.85 --out results/rollback.wav" >"$out/rollback.log" 2>&1
adb pull "$dev/results/rollback.wav" "$out/"
cmp "$out/R0/short.wav" "$out/rollback.wav"
for profile in R0 P1D; do
    m1_profile sm6650 "$profile"
    prefix="$base $(paste -sd' ' "$out/$profile/config.txt") platform=sm6650 bin=bin inputs=input tok=model/voxcpm-tokenizer.gguf model=model/$CFG_DEPLOY"
    adb shell "$prefix && action=pairs out=results/$profile/pairs sh input/m1-workload.sh"
    adb pull "$dev/results/$profile/pairs" "$out/$profile/"
    m1_check_pairs "$out/$profile/pairs" "$out/R0/pairs"
done
adb shell "$prefix && out=results/pressure sh input/m1-pressure.sh"
adb pull "$dev/results/pressure" "$out/"
m1_check_pressure "$out/pressure"
(while :; do
    adb shell 'date; cat /sys/devices/system/cpu/cpu[567]/cpufreq/scaling_cur_freq /sys/class/thermal/thermal_zone*/temp'
    sleep 30
done) >"$out/thermal.log" 2>&1 &
monitor=$!
trap 'kill "$monitor" || true; pull_results' EXIT
adb shell "$prefix && action=stress out=results/stress sh input/m1-workload.sh"
kill "$monitor" || true
trap pull_results EXIT
pull_results
trap - EXIT
m1_check_stress "$out/stress"
if ! awk 'NR>1 && $3!=1 {exit 1}' "$out/P1D/pairs/pairs.tsv"; then
    echo MATCHED_WITH_TRUNCATION >"$out/status"
    exit 1
fi
echo PASS >"$out/status"
