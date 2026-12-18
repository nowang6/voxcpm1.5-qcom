#!/usr/bin/env bash
# 首次使用时下载评分权重。已有文件只校验，避免覆盖本地定制权重。
set -euo pipefail
cd "$(dirname "$0")/.."

fetch_model() (
    local path="models/$1" hash=$2 url=$3 tmp
    if [[ -e "$path" ]]; then
        echo "$hash  $path" | sha256sum -c -
        return
    fi
    mkdir -p "$(dirname "$path")"
    tmp=$(mktemp "$path.XXXXXX")
    trap 'unlink "$tmp"' EXIT
    curl -fSL --retry 3 --retry-all-errors --connect-timeout 20 --max-time 600 "$url" -o "$tmp"
    echo "$hash  $tmp" | sha256sum -c -
    mv "$tmp" "$path"
    trap - EXIT
)

dns=https://raw.githubusercontent.com/microsoft/DNS-Challenge/master/DNSMOS/DNSMOS
fetch_model dnsmos/model_v8.onnx \
    9246480c58567bc6affd4200938e77eef49468c8bc7ed3776d109c07456f6e91 "$dns/model_v8.onnx"
fetch_model dnsmos/sig_bak_ovr.onnx \
    269fbebdb513aa23cddfbb593542ecc540284a91849ac50516870e1ac78f6edd "$dns/sig_bak_ovr.onnx"
fetch_model eres2net/pretrained_eres2net.ckpt \
    d8941f5952e31820173c8854562cb6d7897aaa58cd65c18f30d5a2e52d30847d \
    https://www.modelscope.cn/models/iic/speech_eres2net_sv_en_voxceleb_16k/resolve/v1.0.2/pretrained_eres2net.ckpt
