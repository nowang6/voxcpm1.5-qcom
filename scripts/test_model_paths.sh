#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/lib/model-paths.sh
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
mkdir -p "$tmp"/{assets/mock,config,scripts/lib,models,dit-qat-distill}
cp scripts/migrate_model_paths.sh "$tmp/scripts/"
cp scripts/lib/model-paths.sh "$tmp/scripts/lib/"
cp config/model-defaults.env "$tmp/config/"
cp docs/model-variants.md "$tmp/"
cd "$tmp"
echo mock >assets/mock/dit_distill.npz
prefix=voxcpm1.5-0.5b-
for old in distill-unified-dit_fsq_lm10 distill-qat-P-full-fsq_mat19_gptq149_a12 unified-dit_fsq_mat19; do
    touch "models/$prefix$old-f16-q4_0"{.gguf,_info.json}
    [[ $(fp16_baseline "models/$prefix$old-f16-q4_0.gguf") == "models/$prefix${old%-*}-fp16.gguf" ]]
done
[[ $(fp16_baseline "models/$CFG_DEPLOY") == "models/$QAT_FULL_FP16" ]]
[[ $(model_profile "$CFG_DEPLOY") == dit-only ]]
[[ $(model_profile "$CFG_A12") == off ]]
for _ in 1 2; do
    bash scripts/migrate_model_paths.sh
    [[ ! -L dit-qat && -L assets/mock/dit_distill.npz ]]
    [[ $(cat assets/mock/references/cfg/k12_single_v1/dit.npz) == mock ]]
    for old in models/*-f16-q4_0.gguf; do
        new=$(readlink "$old")
        [[ -f models/$new && $(readlink "${old%.gguf}_info.json") == "${new%.gguf}_info.json" ]]
        [[ $(model_profile "${old##*/}") == "$(model_profile "$new")" ]]
    done
    [[ -f models/${prefix}cfg-k12_single_v1-dit_fsq_lm10.gguf && -f models/$CFG_DEPLOY && -f models/${prefix}official-dit_fsq_mat19.gguf ]]
done
mkdir -p dit-qat/runs
touch dit-qat/runs/checkpoint
bash scripts/migrate_model_paths.sh
[[ -f dit-qat-distill/runs/checkpoint && ! -L dit-qat/runs ]]
for name in "$CFG_FP16" "$CFG_Q4" "$CFG_DEPLOY" "$OFFICIAL_FP16" "$QAT_FULL_FP16"; do
    grep -Fq "${name#"$prefix"}" model-variants.md
done
unlink assets/mock/dit_distill.npz
echo local >assets/mock/dit_distill.npz
if bash scripts/migrate_model_paths.sh; then exit 1; fi
[[ $(cat assets/mock/dit_distill.npz) == local && $(cat assets/mock/references/cfg/k12_single_v1/dit.npz) == mock ]]
