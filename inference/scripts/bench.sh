#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/profile.sh
source scripts/lib/host.sh
parse_request bench "$@"
deploy_and_run
