#!/usr/bin/env bash
# shellcheck disable=SC2154 # 共享变量由 load_profile 和 device.sh 设置
set -euo pipefail

check_l4() {
  local log=$1
  if [[ $VOXCPM_DIT_Q8_FUSE9 == on ]]; then grep -Fx "[LocDiT] I8MM=1 Q8_0x9 fuse9=on shared=gate,up swiglu_pack=on" "$log" || return 1; fi
  if [[ $VOXCPM_DIT_F16_PACK9 == on ]]; then grep -Fx "[LocDiT] F16x9 pack9=on" "$log" || return 1; fi
  if [[ $VOXCPM_FEAT_MATMUL5 == on ]]; then grep -Fx "[FeatEnc] matmul5 q8=56 packs=32" "$log" || return 1; fi
  grep -F '[slice] prefix_cond ==' "$log" || return 1
  grep -E '^\[tts\].*stop=1' "$log" || return 1
  awk -F'mu cos=' '/frame0: mu cos=/{n++; ok=($2 ~ /^[0-9]+[.][0-9]+/ && $2+0>=0.999); print}
    END{exit (n!=1 || !ok)}' "$log" || return 1
  grep -F 'FMLAL=1 F16x9' "$log" || return 1
  # DiT 影子关闭的配置不得派生；开启时须恰好派生一次且只重排 21 个 Q8_0。
  if [[ $VOXCPM_DIT_QC == off ]]; then
    if grep -F 'QC 影子派生' "$log"; then return 1; fi
  else
    grep -F 'I8MM=1 Q8_0x9' "$log" || return 1
    [[ $(grep -c '^\[LocDiT\] QC 影子派生' "$log") == 1 ]] || return 1
    grep -E '^\[LocDiT\] QC 影子派生.* q4_copy=0 q8_copy=21 q8_to_q4=0 f16_to_q4=0 f16_to_q8=0( |$)' "$log"
  fi
}

validate_profile() {
  local sample count
  load_profile "$1"
  mkdir -p "$dir"
  profile_env >"$dir/config.txt"
  VOXCPM_PREFILL_DUMP="$dir/dump" OMP_NUM_THREADS=3 taskset -c 5-7 ./build-qcs8550/examples/voxcpm-prefill-forward \
    --threads 3 --model "$model" --mock-dir ../assets/mock --qc "$VOXCPM_PREFILL_QC" \
    >"$dir/l2.log" 2>&1
  test -s "$dir/dump"
  # 性能组以 R0 为数值对照；部署候选的 prefill 配置不同，不比对。
  [[ $full_acceptance == 0 ]] || cmp ../results/R0/dump "$dir/dump"
  VOXCPM_PIPELINE_TRACE="$dir/l4.csv" OMP_NUM_THREADS=3 taskset -c 5-7 \
    ./build-qcs8550/examples/tts-bin --backend cpu --threads 3 --timesteps 10 --model "$model" \
    --prompt-feat ../assets/mock/prefill.npz --manifest ../assets/mock/manifest.json \
    --x0-dir ../assets/mock/captures --reference ../assets/mock/reference.wav \
    --out "$dir/l4.wav" >"$dir/l4.log" 2>&1
  check_l4 "$dir/l4.log"
  awk -v shapes="$dit_shapes" -f scripts/p0_split.awk "$dir/l4.log" >"$dir/l4.split"
  if [[ -n $replay_ref ]]; then
    taskset -c 5-7 "$b/examples/voxcpm-dit-replay" "$model" "$replay_ref" "$dir/open.f32" \
      >"$dir/open.csv" 2>"$dir/open.log"
    grep -F 'q4_copy=0 q8_copy=21 q8_to_q4=0 f16_to_q4=0 f16_to_q8=0' "$dir/open.log"
  fi
  [[ $full_acceptance == 1 ]] || return 0
  VOXCPM_PIPELINE_TRACE="$dir/short.csv" synthesize_clone "$short" short
  synthesize_clone "$short" parallel --parallel-vae
  grep -F "stop=1" "$dir/parallel.log"
  cmp ../results/R0/parallel.wav "$dir/parallel.wav"
  # Linux CLI 的 parallel-vae 默认不借用 AR 池，用集成测试接口覆盖预热与尾块切换。
  PCM_TEST_AR_THREADS=3 PCM_TEST_AR_CPU_MASK=0xe0 PCM_TEST_VAE_WARMUP_AR_TEAM=1 \
    OMP_NUM_THREADS=3 taskset -c 5-7 "$b/examples/pcm-sink-test" --backend cpu --threads 3 --parallel-vae \
    --model "$model" --tokenizer ../models/voxcpm-tokenizer.gguf \
    --prompt-feat ../assets/out/zero_shot_prompt_feat.npz --prompt-text "$(cat ../assets/zero_shot_prompt.txt)" \
    --text "$short" --seed 42 --timesteps 10 --enable-time-stretch --tempo 0.85 \
    --out "$dir/team.wav" >"$dir/team.log" 2>&1
  grep -F "[warmup-team] begin threads=3" "$dir/team.log"
  grep -F "[tail-team] decode threads=3" "$dir/team.log"
  cmp ../results/R0/team.wav "$dir/team.wav"
  VOXCPM_PIPELINE_TRACE="$dir/long.csv" synthesize_clone "$long" long
  for sample in l4 short long; do
    grep -F "stop=1" "$dir/$sample.log"
    test -s "$dir/$sample.csv.frames.csv"
    cut -d, -f1,2 "$dir/$sample.csv.frames.csv" >"$dir/$sample.hashes"
    count=$(sed -n 's/.*帧数=\([0-9]*\) stop=1.*/\1/p' "$dir/$sample.log")
    test "$(wc -l <"$dir/$sample.hashes")" -eq "$((count+1))"
    cmp "../results/R0/$sample.hashes" "$dir/$sample.hashes"
    cmp "../results/R0/$sample.wav" "$dir/$sample.wav"
  done
  cmp ../results/R0/open.csv "$dir/open.csv"
  cmp ../results/R0/open.f32 "$dir/open.f32"
  awk -F, -v n="$frames" 'NR==1 {next}
      $1!=NR-2 || tolower($0) ~ /nan|inf/ {exit 1}
      END {if (NR!=n+1) exit 1}' "$dir/open.csv"
  test "$(stat -c %s "$dir/open.f32")" -eq "$((frames*64*4*4))"
  od -An -v -tf4 "$dir/open.f32" | awk 'tolower($0) ~ /nan|inf/ {bad=1} END {exit bad}'
  check_paths "$dir/short.log" 58
  check_paths "$dir/long.log" 102
}

check_sdot() {
  awk -v lane="$2" -v expected="$3" '/vae_q8_sdot K=/ {
    total++
    if ($NF=="lane=" lane) hits++
    else print $0 > "/dev/stderr"
  }
  END {
    if (total!=expected || hits!=expected) {
      printf "%s 预期 %d 次 SDOT lane=%d，实际命中 %d/%d\n", FILENAME,expected,lane,hits,total > "/dev/stderr"
      exit 1
    }
  }' "$1"
}

check_paths() {
  local log=$1 tokens=$2 columns lm
  if [[ $VOXCPM_DIT_Q8_FUSE9 == on ]]; then grep -Fx "[LocDiT] I8MM=1 Q8_0x9 fuse9=on shared=gate,up swiglu_pack=on" "$log" || return 1; fi
  if [[ $VOXCPM_DIT_F16_PACK9 == on ]]; then grep -Fx "[LocDiT] F16x9 pack9=on" "$log" || return 1; fi
  if [[ $VOXCPM_FEAT_MATMUL5 == on ]]; then grep -Fx "[FeatEnc] matmul5 q8=56 packs=32" "$log" || return 1; fi
  columns=$((tokens * 5))
  if [[ $VOXCPM_PREFILL_AUDIO_ONLY == on ]]; then
    columns=110
    grep -F 'encoded=22 columns=110' "$log"
  fi
  if [[ $VOXCPM_PREFILL_QC == repack_only ]]; then
    grep -E 'request=repack_only .*q8_copy=[1-9][0-9]* q8_to_q4=0 f16_to_q4=0 f16_to_q8=0' "$log"
    grep -F 'prefill 影子已释放' "$log"
    grep -Fx "[FeatEnc] columns=$columns repack_only=paired down=fallback-reduction" "$log"
    for lm in BaseLM ResLM; do
      grep -Fx "[$lm] T=$tokens fallback-reduction bytes=0 conversions=0" "$log"
    done
  fi
  if [[ $VOXCPM_PREFILL_FMLAL == on ]]; then
    # mat19 保留 4 个 gate/up、2 个 o、9 个 k/v 和 4 个 down。共享输入后需 17 次转换。
    grep -F "prefill_fmlal 1024x4096=4 1024x1024=2 1024x128=9 4096x1024=4 casts=17 T=$tokens" "$log" || return 1
  fi
  if [[ $VOXCPM_VAE_REPACK =~ ^(q8|all)$ ]]; then
    grep -F 'q8=5' "$log"
    local lane=0
    if [[ $VOXCPM_VAE_Q8_LANE == on ]]; then lane=1; fi
    check_sdot "$log" "$lane" 10
  fi
  if [[ $VOXCPM_VAE_REPACK =~ ^(q4|all)$ ]]; then
    grep -F 'q4=16' "$log"
    # 预热和稳态各 16 个实际命中。派生成功后仍可能因归约不兼容而回退。
    test "$(grep -c '^\[VAE\] pointwise .* REPACK$' "$log")" -eq 32
    test "$(grep -c '^\[VAE\] pointwise ' "$log")" -eq 32
  fi
  if [[ $VOXCPM_VAE_STREAM_DW == on ]]; then grep -F 'stream_dw=15 sites=21' "$log"; fi
  if [[ $VOXCPM_VAE_FUSE == on ]]; then grep -F 'fuse residual=15 overlap=5' "$log"; fi
}

verification_manifest() (
  cd "$1"
  shift
  find "$@" -type f -print0 | LC_ALL=C sort -z | xargs -0 -r sha256sum
  sha256sum *.txt profiles.tsv checksums boot-id
  if [[ -f vae-stream.log ]]; then sha256sum ./*.log; fi
)

# 仅复用本次启动内同构建、同输入、同预设的完整 verify。任何不一致均停止。
reuse_verification() {
  [[ $action == bench && $REUSE_VERIFY =~ ^profiles-[a-zA-Z0-9]{8}$ ]] || return 2
  local src="../../$REUSE_VERIFY/results" name
  grep -qx PASS "$src/status"
  grep -Fq ' verify rounds=' "$src/run.txt"
  for name in checksums profiles.tsv boot-id short.txt long.txt; do
    cmp "$src/$name" "../results/$name"
  done
  verification_manifest "$src" "$@" | cmp "$src/evidence.sha256" -
  for name in "$@"; do
    grep -q "^$name PASS " "$src/acceptance.txt"
    [[ ! -e ../results/$name ]] || return 1
    cp -a "$src/$name" ../results/
  done
  cp "$src/acceptance.txt" ../results/
  echo "复用 $REUSE_VERIFY 的验收" | tee -a ../results/acceptance.txt
}

verify_profiles() {
  local candidate test_name frames
  local -a binaries
  load_profile "$1"
  profile_binaries
  local -a files=("${binaries[@]/#/$b/examples/}" "$b"/ggml/src/libggml*.so.0
    ../models/voxcpm-tokenizer.gguf ../assets/out/zero_shot_prompt_feat.npz ../assets/zero_shot_prompt.txt)
  {
    sha256sum ../config/model-defaults.env "$model" "${files[@]}" scripts/{board,profile}.sh scripts/lib/*.sh scripts/{p0_split,rtf}.awk
    find -L ../assets/mock -type f -print0 | LC_ALL=C sort -z | xargs -0 -r sha256sum
  } >../results/checksums
  cat /proc/sys/kernel/random/boot_id >../results/boot-id
  if [[ -n ${REUSE_VERIFY:-} ]]; then
    reuse_verification "$@"
    return
  fi
  if [[ $full_acceptance == 0 ]]; then
    validate_profile "$group"
    echo "$group PASS L2 L4" >>../results/acceptance.txt
    return
  fi
  frames=$(awk -F'[:,]' '/"num_frames"/{print $2+0;exit}' ../assets/mock/manifest.json)
  test "$frames" -gt 0
  for test_name in dit-matmul9 feat-matmul5 prefill-audio-only repack-only prefill-matmul vae-repack; do
    taskset -c 5-7 "$b/examples/$test_name-test" full >"../results/$test_name.log" 2>&1
  done
  VOXCPM_VAE_Q8_LANE=off taskset -c 5-7 "$b/examples/vae-stream-kernel-test" "$model" >../results/vae-stream.log 2>&1
  for candidate in "$@"; do
    load_profile "$candidate"
    if [[ $VOXCPM_VAE_Q8_LANE == on ]]; then
      VOXCPM_VAE_Q8_LANE=on taskset -c 5-7 "$b/examples/vae-stream-kernel-test" "$model" >../results/vae-stream-lane.log 2>&1
      check_sdot ../results/vae-stream-lane.log 1 40
    fi
    validate_profile "$candidate"
    echo "$candidate PASS L2 L4 replay clone parallel team" >>../results/acceptance.txt
  done
}
