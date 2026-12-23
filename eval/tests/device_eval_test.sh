#!/usr/bin/env bash
# 本地模拟设备端文件和进程状态，禁止调用真实 adb。
set -euo pipefail
cd "$(dirname "$0")/.."
fake=$(mktemp -d)
trap 'rm -rf "$fake"' EXIT
export fake RESULTS_ROOT="$fake/local"
adb() {
    case $1 in
        root|push) return 0 ;;
        pull) cp "${2/\/data\/local\/tmp\/voxcpm-mp/$fake}" "$3" ;;
        shell)
            case $2 in
                pgrep*) if [[ -f $fake/running ]]; then echo 42; else [[ $2 = *'||'* ]]; fi ;;
                'for c in'*) return 0 ;;
                *nohup*) touch "$fake/running"; echo 42 >"$fake/eval/runner.pid" ;;
                *) bash -c "${2//\/data\/local\/tmp\/voxcpm-mp/$fake}" ;;
            esac ;;
        *) return 1 ;;
    esac
}
export -f adb
nohup() { "$@"; }
export -f nohup
dev() { bash scripts/device_eval.sh "$@"; }
export EVAL_LANG=zh
dev push
FRESH=1 dev start
echo ok > "$fake/eval/out/1.wav"
export EVAL_LANG=en
if FRESH=1 dev start || dev push || dev pull; then exit 1; fi
test -s "$fake/eval/out/1.wav"
rm "$fake/running"
echo "done" >"$fake/eval/eval.log"
touch "$fake/eval/ALL_DONE"
EVAL_LANG=zh dev wait
grep -qx "done" "$RESULTS_ROOT/zh.log"
if FRESH=1 dev start; then exit 1; fi
dev push
if dev start || dev pull; then exit 1; fi
EVAL_LANG=zh dev pull
test -f "$RESULTS_ROOT/zero_shot/zh/wavs/1.wav"
FRESH=1 dev start
test ! -f "$fake/eval/out/1.wav"

if (export DIT_QC=cpu_q5; source scripts/eval_config.sh); then exit 1; fi
if (export PREFILL_QC=cpu_q8; source scripts/eval_config.sh); then exit 1; fi
QC_ENV='VOXCPM_VAE_FUSE=on VOXCPM_PREFILL_QC=repack_only'
source scripts/eval_config.sh
[[ $QC_ENV == *PREFILL_QC=repack_only*VAE_FUSE=on* ]]
DEV_EVAL="$fake/eval"
MANIFEST_TSV=data/manifests
split -n r/2 -d --suffix-length=1 "$MANIFEST_TSV/zh.tsv" "$fake/chunk"
for i in 0 1; do
  mv "$fake/chunk$i" "$DEV_EVAL/eval_manifest_$i.tsv"
  mkdir "$DEV_EVAL/out_$i"
  touch "$DEV_EVAL/ALL_DONE_$i"
done
if check_parallel_campaign zh 2 expected; then exit 1; fi
export LEGACY_PARALLEL_LANG=zh
check_parallel_campaign zh 2 expected
echo wrong >> "$DEV_EVAL/eval_manifest_0.tsv"
if check_parallel_campaign zh 2 expected; then exit 1; fi
echo mismatch > "$DEV_EVAL/parallel.campaign"
if check_parallel_campaign zh 2 expected; then exit 1; fi
echo expected > "$DEV_EVAL/parallel.campaign"
check_parallel_campaign zh 2 expected
