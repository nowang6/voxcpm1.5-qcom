#!/usr/bin/env bash
# 兼容旧板端入口，保留默认计时组与 AB/P1A 专项的计时范围。
set -euo pipefail
if (($# == 0)); then set -- A4 B4 AB; fi
if [[ $# != 2 || $1 != AB || $2 != P1A ]]; then set -- R0 "$@"; fi
exec bash "$(dirname "$0")/board.sh" bench 5 "$@"
