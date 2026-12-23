#!/usr/bin/env bash
# shellcheck disable=SC2154
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
source ../inference/scripts/lib/m1.sh
export M1_DEVICE_RUN=${1:?指定 m1-android-XXXXXXXX 验收目录名}
[[ $M1_DEVICE_RUN =~ ^m1-android-[a-zA-Z0-9]{8}$ ]]
root=../assets/out/$M1_DEVICE_RUN
grep -Eqx 'PASS|MATCHED_WITH_TRUNCATION' "$root/status"
dev=/data/local/tmp/voxcpm-mp/$M1_DEVICE_RUN
m1_profile sm6650 P1D
profile_env | cmp "$root/P1D/config.txt" -
export MODEL=$CFG_DEPLOY TIMESTEPS=10
QC_ENV=$(profile_env | paste -sd' ')
export QC_ENV
# 与经过验收的配方逐项比较，拒绝残留的层过滤或额外开关。
(
    source scripts/eval_config.sh
    tr ' ' '\n' <<<"$QC_ENV" | sed '/^$/d' | LC_ALL=C sort | cmp "$root/P1D/config.txt" -
)
RESULTS_ROOT=$(mktemp -d "$PWD/$root/hard-XXXXXXXX")
export RESULTS_ROOT
echo "$RESULTS_ROOT"
adb root
adb wait-for-device
adb shell "cd $dev && sha256sum -c checksums" >"$RESULTS_ROOT/deploy.log"
adb shell "cat $dev/checksums" | tr -d '\r' | cmp "$root/checksums" -
# 仅对新部署的空评测目录启动，已有实验和失败样本须保留。
adb shell "test ! -e $dev/eval"
restore_governor() {
    # shellcheck disable=SC2016
    adb shell 'for c in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do echo walt > "$c"; done'
}
trap restore_governor EXIT
for lang in hard_zh hard_en; do
    export EVAL_LANG=$lang
    bash scripts/device_eval.sh push
    bash scripts/device_eval.sh start
    while ! adb shell "test -f $dev/eval/ALL_DONE"; do
        sleep 30
        adb shell "test -f $dev/eval/ALL_DONE || pgrep -f '$dev/eval/[r]un_eval[.]sh'"
        adb shell 'date; cat /sys/class/thermal/thermal_zone*/temp' >>"$RESULTS_ROOT/thermal.log"
    done
    bash scripts/device_eval.sh pull
    adb shell "mv $dev/eval $dev/eval-$lang"
    adb pull "$dev/eval-$lang/eval.log" "$RESULTS_ROOT/$lang.log"
done
restore_governor
trap - EXIT
bash eval_all.sh --decode-root "$RESULTS_ROOT/zero_shot" --langs 'hard_zh hard_en'
python scripts/m1_report.py "$RESULTS_ROOT"
