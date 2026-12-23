#!/usr/bin/env bash
# shellcheck disable=SC2154
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/lib/m1.sh
id=${1:?指定 verify 目录名}
[[ $id =~ ^profiles-[a-zA-Z0-9]{8}$ ]]
root=code/voxcpm1.5-qcom/$id
base=../assets/out/$id
grep -qx PASS "$base/status"
for group in R0 AB P1D; do
    grep -qx "$group PASS L2 L4 replay clone parallel team" "$base/acceptance.txt"
done
out=$(mktemp -d "$base/m1-XXXXXXXX")
echo "$out"
run=${out##*/}
mkdir "$out/input"
cp tests/m1-pairs.tsv "$out/input/pairs.tsv"
cp ../assets/{zero_shot_prompt.txt,out/zero_shot_prompt_feat.npz} "$out/input/"
while IFS=$'\t' read -r lang uid _; do
    cp "../eval/data/prompt_feats/$lang/$uid.npz" "$out/input/$lang-$uid.npz"
done <tests/m1-pairs.tsv
cp scripts/m1-workload.sh scripts/m1-pressure.sh "$out/input/"
m1_profile qcs8550 P1D
m1_digest
for group in R0 P1D; do
    m1_profile qcs8550 "$group"
    profile_env | cmp "$base/$group/config.txt" -
    profile_env >"$out/input/$group.env"
done
rsync -a "$out/input/" "qu:$root/$run/"
trap 'rsync -a "qu:$root/$run/" "$out/device/"' EXIT
# shellcheck disable=SC2029
ssh qu "cd $root/inference && bash -s -- $run $model" <<'REMOTE'
set -euo pipefail
exec 9>"$HOME/.voxcpm-qcs8550.lock"
flock 9
grep -qx PASS ../results/status
cmp ../results/boot-id /proc/sys/kernel/random/boot_id
sha256sum -c ../results/checksums >"../$1/check.log"
export platform=qcs8550 inputs="../$1" model="$2" tok=../models/voxcpm-tokenizer.gguf
export bin=./build-qcs8550/examples LD_LIBRARY_PATH="$PWD/build-qcs8550/ggml/src"
grep -m1 Features /proc/cpuinfo >"$inputs/cpu"
for feature in asimddp asimdfhm i8mm; do grep -qw "$feature" "$inputs/cpu"; done
failed=0
for group in R0 P1D; do
    cmp "$inputs/$group.env" "../results/$group/config.txt"
    export action=pairs out="$inputs/$group"
    while read -r setting; do export "$setting"; done <"$inputs/$group.env"
    bash "$inputs/m1-workload.sh"
    test "$(find "$out" -name '*.wav' | wc -l)" -eq 16
    for wav in "$out"/*.wav; do
        name=${wav##*/}
        cmp "$inputs/R0/$name" "$wav" || failed=1
        grep -q 'stop=1' "${wav%.wav}.log" || { echo "$wav stop=0"; }
        cut -d, -f1,2 "${wav%.wav}.csv.frames.csv" >"${wav%.wav}.hash"
        cmp "$inputs/R0/${name%.wav}.hash" "${wav%.wav}.hash" || failed=1
    done
done
# 切回同构建 R0，复核已冻结的短句。
(
    source scripts/profile.sh
    source scripts/lib/device.sh
    load_profile R0
    dir=$inputs
    synthesize_clone "$short" rollback
    cmp ../results/R0/short.wav "$inputs/rollback.wav"
)
out="$inputs/pressure" bash "$inputs/m1-pressure.sh"
export action=stress out="$inputs/stress"
(while :; do
    date +%s
    for f in /sys/devices/system/cpu/cpu[567]/cpufreq/scaling_cur_freq /sys/class/thermal/thermal_zone*/temp; do
        if [[ -r $f ]] && read -r value 2>/dev/null <"$f"; then echo "$f $value"; fi
    done
    sleep 30
done) >"$inputs/thermal.log" &
monitor=$!
trap 'kill "$monitor" || true' EXIT
bash "$inputs/m1-workload.sh"
echo PASS >"$out/status"
exit "$failed"
REMOTE
rsync -a "qu:$root/$run/" "$out/device/"
trap - EXIT
for group in R0 P1D; do
    m1_check_pairs "$out/device/$group" "$out/device/R0"
done
m1_check_pressure "$out/device/pressure"
m1_check_stress "$out/device/stress"
if ! awk 'NR>1 && $3!=1 {exit 1}' "$out/device/P1D/pairs.tsv"; then
    echo MATCHED_WITH_TRUNCATION >"$out/status"
    exit 1
fi
echo PASS >"$out/status"
