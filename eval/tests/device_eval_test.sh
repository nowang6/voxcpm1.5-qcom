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
                *nohup*) touch "$fake/running" ;;
                *) bash -c "${2//\/data\/local\/tmp\/voxcpm-mp/$fake}" ;;
            esac ;;
        *) return 1 ;;
    esac
}
export -f adb
dev() { bash scripts/device_eval.sh "$@"; }
export EVAL_LANG=zh
dev push
FRESH=1 dev start
echo ok > "$fake/eval/out/1.wav"
export EVAL_LANG=en
if FRESH=1 dev start || dev push || dev pull; then exit 1; fi
test -s "$fake/eval/out/1.wav"
rm "$fake/running"
if FRESH=1 dev start; then exit 1; fi
dev push
if dev start || dev pull; then exit 1; fi
EVAL_LANG=zh dev pull
test -f "$RESULTS_ROOT/zero_shot/zh/wavs/1.wav"
FRESH=1 dev start
test ! -f "$fake/eval/out/1.wav"
