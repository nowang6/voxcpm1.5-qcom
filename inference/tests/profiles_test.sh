#!/usr/bin/env bash
# shellcheck disable=SC2154 # 被测脚本的输出变量
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/profile.sh
source scripts/lib/host.sh
source scripts/lib/acceptance.sh
source scripts/lib/metrics.sh
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

load_profile P1-D
[[ $group == P1D && $VOXCPM_DIT_Q8_FUSE9 == on && $VOXCPM_DIT_F16_PACK9 == on ]]
load_profile P1-C
[[ $group == P1C && $VOXCPM_DIT_Q8_FUSE9 == off && $VOXCPM_DIT_F16_PACK9 == on && $VOXCPM_FEAT_MATMUL5 == on ]]
load_profile P1-B
[[ $group == P1B && $VOXCPM_FEAT_MATMUL5 == on && $VOXCPM_VAE_Q8_LANE == on ]]
# 固定旧脚本的 12 个组合。刻意从 P1A 回退，检查环境不会串组。
export VOXCPM_LM_QC=cpu_q4 VOXCPM_DIT_QC_LAYERS=3 VOXCPM_PROFILE_OPS=1
while read -r name expected; do
  load_profile "$name"
  [[ $VOXCPM_FEAT_MATMUL5 == off ]]
  [[ ! -v VOXCPM_PROFILE_OPS && ! -v VOXCPM_DIT_QC_LAYERS ]]
  [[ $VOXCPM_LM_QC == off && $VOXCPM_DIT_QC == cpu_q4 && $VOXCPM_DIT_QC_SCOPE == mlp ]]
  [[ $VOXCPM_DIT_MATMUL9 == all && $VOXCPM_DIT_ROW_SPLIT == auto ]]
  [[ $model == "../models/$CFG_DEPLOY" && $QAT_FULL_REF == assets/mock/references/cfg-qat/P-full/dit.npz ]]
  [[ $CFG_TEACHER_REF == assets/mock/references/cfg/k12_single_v1/dit.npz ]]
  actual="$VOXCPM_PREFILL_QC $VOXCPM_PREFILL_FMLAL $VOXCPM_PREFILL_AUDIO_ONLY"
  actual+=" $VOXCPM_VAE_REPACK $VOXCPM_VAE_STREAM_DW $VOXCPM_VAE_FUSE $VOXCPM_VAE_Q8_LANE"
  [[ $actual == "$expected" ]]
done <<'CASES'
P1A repack_only on on all on on on
R0 off off off off off off off
A1 repack_only off off off off off off
A2 off on off off off off off
A3 off off on off off off off
A4 repack_only on on off off off off
B1 off off off q8 off off off
B2 off off off q4 off off off
B3 off off off off on off off
B12 off off off all off off off
B4 off off off all on on off
AB repack_only on on all on on off
CASES

# 性能对照 R0 与默认部署使用相同模型和推理开关。
load_profile R0
profile_env >"$tmp/reference.env"
parse_request run
profile_env >"$tmp/default.env"
cmp "$tmp/reference.env" "$tmp/default.env"
[[ $model == *-cfg-qat-P-full-fsq_mat19_gptq149_a12.gguf ]]
[[ $VOXCPM_DIT_QC == cpu_q4 && $VOXCPM_PREFILL_QC == off && $VOXCPM_LM_QC == off ]]
parse_request run --profile a12
[[ $model == *-cfg-k12_single_v1-dit_fsq_mat19_gptq149_a12.gguf ]]
[[ $VOXCPM_DIT_QC == off && $VOXCPM_PREFILL_QC == off && $VOXCPM_LM_QC == off ]]
parse_request bench
[[ ${profiles[*]} == 'AB P1A' && $rounds == 5 ]]
parse_request bench --profiles reference,baseline,fast,P1-A --rounds 3
[[ ${profiles[*]} == 'R0 AB P1A' && $rounds == 3 ]]
for bad in 'deploy,fast' 'fast,' 'R0,,AB' '../R0' 'unrecognized'; do
  if parse_request bench --profiles "$bad"; then exit 1; fi
done
for bad in 0 2 -1 01 x; do
  if parse_request bench --rounds "$bad"; then exit 1; fi
done
bash scripts/profile.sh --list | awk -F'\t' 'NR==1 && ($3!="DIT_F16_PACK9" || $4!="DIT_MATMUL9") {exit 1}
  NF!=17 || seen[$1]++ {exit 1} END{if(NR!=18) exit 1}'

load_profile A2
echo '[BaseLM] prefill_fmlal 1024x4096=4 1024x1024=2 1024x128=9 4096x1024=4 casts=17 T=58' >"$tmp/mat19"
check_paths "$tmp/mat19" 58
echo '[BaseLM] prefill_fmlal 1024x4096=20 1024x1024=20 1024x128=20 4096x1024=10 casts=40 T=58' >"$tmp/lm10"
if check_paths "$tmp/lm10" 58; then exit 1; fi

load_profile fast
cat >"$tmp/good" <<'LOG'
[slice] prefix_cond == frame_0000 cond（max|Δ|=0）
[tts] 帧数=128 stop=1
[m5] frame0: mu cos=0.999239，latent cos=0.996065
[LocDiT] FMLAL=1 F16x9
[LocDiT] I8MM=1 Q8_0x9
[LocDiT] QC 影子派生 q4_copy=0 q8_copy=21 q8_to_q4=0 f16_to_q4=0 f16_to_q8=0
LOG
check_l4 "$tmp/good"
for edit in '/prefix_cond/d' 's/0.999239/0.998999/' 's/stop=1/stop=0/' 's/copy=21/copy=2/' 's/f16_to_q8=0/f16_to_q8=1/'; do
  sed "$edit" "$tmp/good" >"$tmp/bad"
  if check_l4 "$tmp/bad"; then exit 1; fi
done
load_profile P1B
if check_l4 "$tmp/good"; then exit 1; fi
{ cat "$tmp/good"; echo "[FeatEnc] matmul5 q8=56 packs=32"; } >"$tmp/feat5"
check_l4 "$tmp/feat5"
load_profile P1C
if check_l4 "$tmp/feat5"; then exit 1; fi
echo "[LocDiT] F16x9 pack9=on" >>"$tmp/feat5"
check_l4 "$tmp/feat5"
load_profile P1D
if check_l4 "$tmp/feat5"; then exit 1; fi
echo "[LocDiT] I8MM=1 Q8_0x9 fuse9=on shared=gate,up swiglu_pack=on" >>"$tmp/feat5"
check_l4 "$tmp/feat5"
load_profile deploy
check_l4 "$tmp/good"
cp "$tmp/good" "$tmp/deploy"
load_profile a12
if check_l4 "$tmp/good"; then exit 1; fi
sed '/QC 影子派生/d; /I8MM/d' "$tmp/good" >"$tmp/a12"
check_l4 "$tmp/a12"

mkdir "$tmp/AB"
for sample in short long; do
  for r in 1 2 3; do
    printf '[perf] 耗时明细 prefill 100 decoder(AR+VAE) %d\n[audio] output_s=1.0\n' \
      "$((2000 - r*100))" >"$tmp/AB/$sample-r$r.log"
  done
done
summarize_results "$tmp" 3 AB
awk -F'\t' 'NR>1 && ($3!="r2" || $6!=1900 || $8!=1.9){exit 1} END{if(NR!=3)exit 1}' "$tmp/summary.tsv"

# 声明表：部署候选只跑 L2/L4；a12 全 F16、无开环参考、无 Q8 形状；性能组对 P-full 参考并完整验收。
load_profile deploy
[[ $full_acceptance == 0 && $replay_ref == "../$CFG_TEACHER_REF" && $expect_profile == dit-only ]]
[[ $model == ../models/$CFG_DEPLOY && $dit_shapes == '1024x1024 1024x128 1024x4096 4096x1024 32x1024 128x256' ]]
deploy_shapes=$dit_shapes
load_profile a12
[[ $full_acceptance == 0 && -z $replay_ref && $expect_profile == off && $model == ../models/$CFG_A12 ]]
[[ $dit_shapes == '1024x1024 1024x128 1024x4096 4096x1024' ]]
a12_shapes=$dit_shapes
load_profile P1A
[[ $full_acceptance == 1 && $replay_ref == "../$QAT_FULL_REF" && $dit_shapes == "$deploy_shapes" ]]

# 全 F16 只出现四种形状，不能按 P-full 检查，也不能让 P-full 缺两种仍通过。
for profile in a12 deploy P1A; do
  load_profile "$profile"
  read -ra shapes <<<"$dit_shapes"
  {
    echo "[dit-split] mode=auto pin_requested=1 shapes=${#shapes[@]}"
    for shape in "${shapes[@]}"; do
      echo "[dit-split] k=${shape%x*} m=${shape#*x} nth=3 加权 bounds=0,32,64,${shape#*x} cpu=5,6,7"
    done
  } >"$tmp/$profile.split"
  awk -v shapes="$dit_shapes" -f scripts/p0_split.awk "$tmp/$profile.split"
  if sed 's/cpu=5,6,7/cpu=5,5,7/' "$tmp/$profile.split" | awk -v shapes="$dit_shapes" -f scripts/p0_split.awk; then exit 1; fi
done
if awk -f scripts/p0_split.awk "$tmp/deploy.split"; then exit 1; fi
if awk -v shapes="$deploy_shapes" -f scripts/p0_split.awk "$tmp/a12.split"; then exit 1; fi
if awk -v shapes="$a12_shapes" -f scripts/p0_split.awk "$tmp/deploy.split"; then exit 1; fi

# 模拟板端命令，验证 L4 失败时进程退出并保留诊断，不进入克隆合成。
mkdir -p "$tmp/inference" "$tmp/bin" "$tmp/assets/mock"
echo mock >"$tmp/assets/zero_shot_prompt.txt"
cp -r scripts "$tmp/inference/"
cp -r ../config "$tmp/"
cat >"$tmp/bin/taskset" <<'STUB'
#!/usr/bin/env bash
set -euo pipefail
if [[ -v VOXCPM_PREFILL_DUMP ]]; then
  echo mock >"$VOXCPM_PREFILL_DUMP"
elif [[ $* == *voxcpm-dit-replay* ]]; then
  cat "$HOME/deploy" >&2
elif [[ -v VOXCPM_PIPELINE_TRACE ]]; then
  cat "$HOME/deploy" "$HOME/deploy.split"
else
  echo clone >>"$HOME/calls"
  cat "$HOME/deploy" "$HOME/deploy.split"
fi
STUB
printf '#!/usr/bin/env bash\nset -euo pipefail\necho mock\n' >"$tmp/bin/sha256sum"
chmod +x "$tmp/bin/"*
(
  export HOME="$tmp" PATH="$tmp/bin:$PATH"
  cd "$tmp/inference"
  bash scripts/board.sh verify 5 deploy
  [[ $(cat ../results/status) == PASS && ! -e ../calls ]]
  sed -i 's/stop=1/stop=0/' ../deploy
  if bash scripts/board.sh run 5 deploy; then exit 1; fi
  [[ $(cat ../results/status) == FAILED && ! -e ../calls ]]
  sed -i 's/stop=0/stop=1/' ../deploy
  bash scripts/board.sh run 5 deploy
  [[ $(cat ../results/status) == PASS && $(cat ../calls) == clone ]]
)

# 参数错误须覆盖旧 PASS，兼容入口无参仍按旧顺序计时。
(
  export HOME="$tmp"
  cd "$tmp/inference"
  if bash scripts/board.sh bench 5 bogus; then exit 1; fi
  [[ $(cat ../results/status) == FAILED ]]
  printf 'echo "$*"\n' >scripts/board.sh
  [[ $(bash scripts/p0_qcs8550.sh) == 'bench 5 R0 A4 B4 AB' ]]
  [[ $(bash scripts/p0_qcs8550.sh AB P1A) == 'bench 5 AB P1A' ]]
)
parse_request verify --profiles baseline,fast
[[ ${profiles[*]} == 'AB P1A' ]]
parse_request bench --reuse profiles-aaaa1234
[[ $reuse == profiles-aaaa1234 ]]
if parse_request bench --reuse ../escape; then exit 1; fi
(
  profile_env() {
    if [[ $group == AB ]]; then printf 'VOXCPM_B=2\nVOXCPM_A=x=y\n'
    else printf 'VOXCPM_A=1\nVOXCPM_B=2\n'; fi
  }
  [[ $(profile_table R0 AB | tail -1 | cut -f3-) == $'x=y\t2' ]]
  profile_env() {
    echo VOXCPM_A=1
    if [[ $group == R0 ]]; then echo VOXCPM_B=2; fi
  }
  if profile_table R0 AB; then exit 1; fi
)
mkdir "$tmp"/thermal_zone{0,1}
echo aoss-0 >"$tmp/thermal_zone0/type"
if cpu_temperature "$tmp"; then exit 1; fi
echo cpu-0 >"$tmp/thermal_zone0/type"
echo cpuss-1 >"$tmp/thermal_zone1/type"
echo 40100 >"$tmp/thermal_zone0/temp"
echo 39200 >"$tmp/thermal_zone1/temp"
[[ $(cpu_temperature "$tmp") == 40100 ]]
echo bogus >"$tmp/thermal_zone0/temp"
if cpu_temperature "$tmp"; then exit 1; fi
echo 'vae_q8_sdot K=128 lane=1' >"$tmp/lane"
check_sdot "$tmp/lane" 1 1
if check_sdot "$tmp/lane" 0 1; then exit 1; fi

# 逐项启用定义表中的开关，空日志必须被拒绝。lane 组合另用错误布局的完整日志。
mapfile -t p0_keys < <(sed -n 's/^P0(\([^,]*\),.*/\1/p' src/p0-options.def)
declare -A active=()
for name in "${profile_names[@]}"; do
  load_profile "$name"
  for key in "${p0_keys[@]}"; do
    var="VOXCPM_$key"
    value=${!var:?预设未定义该开关}
    if [[ $value != off ]]; then active[$key=$value]=1; fi
  done
done
for pair in "${!active[@]}"; do
  key=${pair%%=*}
  var="VOXCPM_$key"
  value=${pair#*=}
  if [[ $key == VAE_Q8_LANE ]]; then
    { echo q8=5; for ((i=0;i<10;i++)); do echo 'vae_q8_sdot K=128 lane=0'; done; } >"$tmp/nonlane"
    if bash -ec 'source scripts/profile.sh; source scripts/lib/acceptance.sh
      load_profile B1; export VOXCPM_VAE_Q8_LANE=on; check_paths "$1" 58' _ "$tmp/nonlane"; then exit 1; fi
  elif bash -ec 'source scripts/profile.sh; source scripts/lib/acceptance.sh
      load_profile R0; export "$1=$2"; check_paths /dev/null 58' _ "$var" "$value"; then
    echo "$var 缺少验收检查" >&2
    exit 1
  fi
done

# 使用真实哈希验证复用门控，构建或验收证据变化必须拒绝。
(
  root="$tmp/profiles-aaaa1234/results"
  mkdir -p "$root/deploy" "$tmp/fresh/inference" "$tmp/fresh/results"
  cp scripts/lib/acceptance.sh "$tmp/fresh/inference/"
  echo PASS >"$root/status"
  echo 'cpu verify rounds=5 deploy' >"$root/run.txt"
  echo 'deploy PASS L2 L4' >"$root/acceptance.txt"
  echo evidence >"$root/deploy/l4.log"
  for name in checksums profiles.tsv boot-id short.txt long.txt; do
    echo "$name" >"$root/$name"
    cp "$root/$name" "$tmp/fresh/results/"
  done
  verification_manifest "$root" deploy >"$root/evidence.sha256"
  cd "$tmp/fresh/inference"
  export action=bench REUSE_VERIFY=profiles-aaaa1234
  echo changed >>../results/checksums
  if bash -ec 'source acceptance.sh; reuse_verification deploy'; then exit 1; fi
  cp "$root/checksums" ../results/
  echo changed >"$root/deploy/l4.log"
  if bash -ec 'source acceptance.sh; reuse_verification deploy'; then exit 1; fi
  echo evidence >"$root/deploy/l4.log"
  reuse_verification deploy
  cmp "$root/deploy/l4.log" ../results/deploy/l4.log
)

source scripts/lib/m1.sh
m1_profile qcs8550 P1D
[[ $VOXCPM_DIT_ROW_SPLIT == auto && $VOXCPM_DIT_Q8_FUSE9 == on ]]
m1_profile sm6650 R0
[[ $VOXCPM_DIT_ROW_SPLIT == off && $VOXCPM_DIT_MATMUL9 == all && $VOXCPM_DIT_Q8_FUSE9 == off ]]
if m1_profile sm6650 a12 || m1_profile unknown P1D; then exit 1; fi
m1_profile sm6650 P1D
{
    echo '[dit-split] mode=off pin_requested=1 shapes=6'
    for shape in $dit_shapes; do
        echo "[dit-split] k=${shape%x*} m=${shape#*x} nth=未定 均分（模式 off）"
    done
} >"$tmp/android.log"
m1_check_even "$tmp/android.log"
sed -i '$d' "$tmp/android.log"
if m1_check_even "$tmp/android.log"; then exit 1; fi
