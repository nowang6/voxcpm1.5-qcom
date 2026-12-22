#!/usr/bin/env bash
# lint: no-set-e: 由 qc_env.sh 和 profile.sh 共同加载，不改变调用方 errexit
set -uo pipefail
validate_vae_options() {
  [[ $1 == off || ($1 == on && $2 =~ ^(q8|all)$) ]] || {
    echo "VAE_Q8_LANE=on 要求 VAE_REPACK=q8 或 all" >&2
    return 1
  }
}
