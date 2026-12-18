#!/usr/bin/env bash
# 对某个子集的生成音频计算 WER/CER。
# 用法: score_wer.sh <text_file> <decode_lang_dir> <lang> [n_jobs]
#   text_file:        CV3-Eval 的 text 文件 (uttid + 目标文本)
#   decode_lang_dir:  生成音频目录，内含 wavs/<uttid>.wav；评分结果写在该目录下
#   lang:             zh / en / hard_zh / hard_en (zh 系用 Paraformer 算 CER, 其余用 Whisper large-v3 算 WER)
#   n_jobs:           并行进程数，每个进程独占一张 GPU (CUDA_VISIBLE_DEVICES=rank)，默认 1
set -euo pipefail

if [ $# -lt 3 ]; then
    echo "用法: $0 <text_file> <decode_lang_dir> <lang> [n_jobs]" >&2
    exit 1
fi

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)

input_text=$(readlink -f "$1")
output_dir=$(readlink -f "$2")
lang=$3
n_jobs=${4:-1}

wav_wav_text=${output_dir}/wav_res_ref_text
score_file=${output_dir}/wav_res_ref_text.wer

mkdir -p ${output_dir}

python3 ${SCRIPT_DIR}/build_eval_list.py ${input_text} ${output_dir}/wavs ${wav_wav_text}

timestamp=$(date +%s)
thread_dir=${output_dir}/tmp/thread_metas_${timestamp}/
out_dir=${thread_dir}/results/
mkdir -p ${out_dir}

num=$(wc -l < ${wav_wav_text})
num_per_thread=$(( num / n_jobs + 1 ))
split -l ${num_per_thread} --additional-suffix=.lst -d ${wav_wav_text} ${thread_dir}/thread-

for rank in $(seq 0 $((n_jobs - 1))); do
    sub_score_file=${out_dir}/thread-$(printf %02d ${rank}).wer.out
    if [ -f ${thread_dir}/thread-"$(printf '%02d' "${rank}")".lst ]; then
        CUDA_VISIBLE_DEVICES=${rank} python3 ${SCRIPT_DIR}/run_asr.py \
            ${thread_dir}/thread-"$(printf '%02d' "${rank}")".lst ${sub_score_file} ${lang} &
    fi
done
wait

cat ${out_dir}/thread-*.wer.out > ${out_dir}/merge.out
python3 ${SCRIPT_DIR}/average_wer.py ${out_dir}/merge.out ${score_file}
