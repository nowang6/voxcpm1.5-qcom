#!/usr/bin/env bash
# CV3-Eval 评测总入口: 依次计算 WER/CER、说话人相似度 (SIM)、音质 (DNSMOS)。
# 自包含版本——参考文本与 prompt speaker embedding 均取自本目录 data/，不依赖外部仓库。
#
# 用法:
#   bash eval_all.sh --decode-root <生成音频根目录> [--langs "zh en hard_zh hard_en"] [--asr-njobs 1]
#
# 目录约定:
#   生成音频: <decode-root>/<lang>/wavs/<uttid>.wav   (scripts/device_eval.sh pull 的输出结构)
#   结果输出: <decode-root>/<lang>/{wav_res_ref_text.wer, spk_simi_scores.txt, mos.csv, dnsmos_mean.txt}
#
# 依赖: 本目录 .venv 已激活 (scripts 通过 PATH 中的 python3 调用)。
set -euo pipefail

usage() {
    echo "用法: $0 --decode-root <path> [--langs \"zh en hard_zh hard_en\"] [--asr-njobs 1]" >&2
    exit 1
}

DECODE_ROOT=""
LANGS="zh en hard_zh hard_en"
ASR_NJOBS=1

while [ $# -gt 0 ]; do
    case "$1" in
        --decode-root) DECODE_ROOT=$2; shift 2;;
        --langs) LANGS=$2; shift 2;;
        --asr-njobs) ASR_NJOBS=$2; shift 2;;
        *) echo "未知参数: $1" >&2; usage;;
    esac
done
[ -z "${DECODE_ROOT}" ] && usage

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
bash "$SCRIPT_DIR/scripts/fetch_models.sh"
ERES2NET_CKPT=${SCRIPT_DIR}/models/eres2net/pretrained_eres2net.ckpt
DNSMOS_DIR=${SCRIPT_DIR}/models/dnsmos

for lang in ${LANGS}; do
    decode_dir=${DECODE_ROOT}/${lang}
    text_file=${SCRIPT_DIR}/data/zero_shot/${lang}/text
    [ -d "${decode_dir}/wavs" ] || { echo "跳过 ${lang}: ${decode_dir}/wavs 不存在"; continue; }

    echo "===== [${lang}] 1/3 WER/CER ====="
    bash ${SCRIPT_DIR}/scripts/score_wer.sh ${text_file} ${decode_dir} ${lang} ${ASR_NJOBS}

    find ${decode_dir}/wavs -name "*.wav" | awk -F '/' '{print $NF, $0}' | sed "s@\.wav @ @" \
        > ${decode_dir}/wav.scp

    echo "===== [${lang}] 2/3 SIM (ERes2Net, prompt embedding 缓存) ====="
    python3 ${SCRIPT_DIR}/scripts/eval_speaker_similarity.py \
        --ckpt ${ERES2NET_CKPT} \
        --prompt_embs ${SCRIPT_DIR}/data/prompt_embs/${lang}.npz \
        --hyp_wavs ${decode_dir}/wav.scp \
        --log_file ${decode_dir}/spk_simi_scores.txt \
        --devices "0"

    echo "===== [${lang}] 3/3 DNSMOS ====="
    python3 ${SCRIPT_DIR}/scripts/dnsmos_local_wavscp.py \
        -t ${decode_dir}/wav.scp -e ${DNSMOS_DIR} -o ${decode_dir}/mos.csv
    tail -n +2 ${decode_dir}/mos.csv | awk -F ',' '{ sum += $NF; count++ } END { if (count > 0) print sum / count }' \
        > ${decode_dir}/dnsmos_mean.txt
done

echo ""
echo "========== 汇总 (decode-root: ${DECODE_ROOT}) =========="
printf "%-10s %-12s %-12s %-10s\n" "lang" "WER/CER(%)" "SIM(x100)" "DNSMOS"
for lang in ${LANGS}; do
    decode_dir=${DECODE_ROOT}/${lang}
    wer=$(grep -oP 'WER: \K[0-9.]+' ${decode_dir}/wav_res_ref_text.wer 2>/dev/null || echo "-")
    sim=$(awk '/^avg/{print $3}' ${decode_dir}/spk_simi_scores.txt 2>/dev/null || echo "-")
    dnsmos=$(cat ${decode_dir}/dnsmos_mean.txt 2>/dev/null || echo "-")
    printf "%-10s %-12s %-12s %-10s\n" "${lang}" "${wer}" "${sim}" "${dnsmos}"
done
