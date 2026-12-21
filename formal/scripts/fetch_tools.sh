#!/usr/bin/env bash
# fetch_tools.sh —— 下载固定版本的 tla2tools.jar 到仓库外目录，校验 sha256，并打印 TLC 版本。
# 已存在且哈希一致时不重复下载。受限网络可先 export https_proxy=http://localhost:7890。
set -euo pipefail
# shellcheck source=tlc_lib.sh
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/tlc_lib.sh"

dest=$TLA2TOOLS
if [ -f "$dest" ] && printf '%s  %s\n' "$TLA2TOOLS_SHA256" "$dest" | sha256sum --check --status -; then
    printf 'already present: %s\n' "$dest"
else
    mkdir -p -- "$(dirname -- "$dest")"
    tmp=$dest.part
    rm -f -- "$tmp"
    curl -fL --retry 3 --connect-timeout 20 -o "$tmp" "$TLA2TOOLS_URL"
    printf '%s  %s\n' "$TLA2TOOLS_SHA256" "$tmp" | sha256sum --check -
    mv -- "$tmp" "$dest"
    printf 'downloaded: %s\n' "$dest"
fi
"$JAVA_BIN" -cp "$dest" tlc2.TLC -h 2>&1 | grep -m1 -i 'version' || true
