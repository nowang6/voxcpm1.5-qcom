# VoxCPM1.5 推理

仅支持 VoxCPM1.5 官方版和蒸馏版（8 层 DiT，每个 patch 4 帧）。用 `tts-bin` 克隆参考音色并合成 44.1 kHz PCM16 WAV。**本文所有命令都从 Linux 主机的 `inference/` 目录用 Bash 执行**，设备命令已包含 SSH 或 ADB。

> 合成链路已按 VoxCPM1.5 迁移（2026-12-20）。L4 结果：FP16 frame0 mu cos 0.999750、`dit_fsq_lm10` 候选 0.999373 通过，默认 `q4_0` 0.998857 未达 0.999（[量化验收快照](../quantization/README.md#验收快照)）。QCS8550 已完成 L2、L4、影子核对和 RTF 测量。默认 `q4_0` 未通过 L4，RTF 中位数 2.287 仅作性能记录，未达实时。见[复测记录](../docs/architecture.md#74-qcs8550-复测记录voxcpm152026-12-20)。SM6650 待做。

| 目标 | 准备好输入后按顺序执行 | 主机输出（`../assets/out/`） |
|---|---|---|
| x86_64 开发验证 | [构建](#主机-x86_64) → [主机合成](#主机合成)或[对拍](#主机对拍) | `tts.wav`、`l4.wav` |
| QCS8550 · Ubuntu 22.04 | [交叉编译](#ubuntu--qcs8550-交叉编译) → [部署和 L2](#qcs8550-部署与合成) → [L4](#qcs8550-l4-对拍) → [合成](#qcs8550-合成) | `qcs8550-<时间戳>.wav`、同名 `.log` |
| SM6650 · Android 16 | [自动部署](#sm6650-部署与合成)或[交叉编译](#android--sm6650-交叉编译) → [手动部署和 L2](#sm6650-手动部署与-l2) → [L4](#sm6650-l4-对拍) → [合成](#sm6650-合成) | 自动生成 `tts-cpu.wav`，手动生成 `sm6650.wav` |

性能测试见 [RTF 测量](#rtf-测量)。修改推理代码前阅读[运行时约束](../docs/architecture.md#6-推理运行时)和[开发规则](../AGENTS.md)。推理与量化各自维护 ggml，禁止互换或单向同步。

## 准备输入

| 用途 | 所需文件 |
|---|---|
| 所有流程 | 按[导出与量化说明](../README.md)准备 `../models/voxcpm1.5-0.5b-distill-unified-q4_0.gguf` 和 `../models/voxcpm-tokenizer.gguf` |
| 克隆合成与测速 | `../assets/out/zero_shot_prompt_feat.npz`（`prompt_feat` 为 `[T_a,4,64]`）和匹配的转写 `../assets/zero_shot_prompt.txt` |
| L2、L4 对拍 | 原始 `../assets/mock/` 整包，含 `prefill.npz`、`manifest.json`、`reference.wav` 和完整的 `captures/` |

### 生成参考音色特征

端侧没有音频编码器。首次使用或更换音色时，在主机上用 AudioVAE 编码 `../assets/zero_shot_prompt.wav`。已有匹配的 NPZ 和转写时可跳过。下面的子 Shell 退出后会回到 `inference/`。

VoxCPM1.5 按原仓把参考音频用 soxr 重采样到 44.1 kHz 后编码，不降噪，patch 长度为 7056，产物形状为 `[T_a,4,64]`。`tools/extract_prompt_feat.py` 已按此链路改造（`python -m tools.extract_prompt_feat --self-check` 对 `prefill.npz` 自检通过）。编码须与 `assets/mock` 录制同用 CUDA 设备，结果才能与 `prompt_feat` 逐位一致。本机按下列步骤重提后形状为 `[22,4,64]`。

```bash
(cd ../model-export && source .venv/bin/activate && python - <<'PY'
from pathlib import Path
import numpy as np
import torch
from tools.extract_prompt_feat import build_vae, extract_prompt_feat

assets = Path("../assets")
(assets / "out").mkdir(exist_ok=True)
device = "cuda" if torch.cuda.is_available() else "cpu"
feat = extract_prompt_feat(build_vae(device), str(assets / "zero_shot_prompt.wav"), device).numpy()
np.savez(assets / "out/zero_shot_prompt_feat.npz", prompt_feat=np.ascontiguousarray(feat))
PY
)
```

## 构建

从其他工程复制的构建目录可能仍指向原源码。若 CMakeCache.txt 的 CMAKE_HOME_DIRECTORY 与当前工程不符，请另用空构建目录并同步调整后续命令的目录名。

只需构建目标平台。要运行回归测试或 [DiT 专项检查](#dit-九列矩阵乘法)，在对应的 CMake 配置命令中加 `-DVOXCPM_BUILD_TESTS=ON`。依赖模型、分词器和参考音色的集成测试另加 `-DVOXCPM_BUILD_INTEGRATION_TESTS=ON`。

### 主机 x86_64

```bash
cmake -B build-host -DCMAKE_BUILD_TYPE=Release
cmake --build build-host -j"$(nproc)"
```

启用测试后运行 `ctest --test-dir build-host --output-on-failure`。日常无模型层用 `ctest --test-dir build-host -L '^(unit|graph)$' --no-tests=error --output-on-failure`。集成层须显式启用，缺资产时脚本会列出缺项。本机无 I8MM，自动跳过影子派生，设备配置仍需上板验证。

### Ubuntu / QCS8550 交叉编译

主机需安装 AArch64 交叉编译器和 rsync，且能用 `ssh qu` 登录开发板。

```bash
cmake -B build-qcs8550 -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_SYSTEM_NAME=Linux -DCMAKE_SYSTEM_PROCESSOR=aarch64 \
  -DCMAKE_C_COMPILER=aarch64-linux-gnu-gcc -DCMAKE_CXX_COMPILER=aarch64-linux-gnu-g++ \
  -DGGML_CPU_ARM_ARCH=armv8.6-a+dotprod+i8mm
cmake --build build-qcs8550 -j"$(nproc)"
```

### Android / SM6650 交叉编译

使用 NDK r27d。选择[自动部署](#sm6650-部署与合成)时脚本会自行编译。

```bash
cmake -B build-android -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_TOOLCHAIN_FILE="$HOME/android-ndk-r27d/build/cmake/android.toolchain.cmake" \
  -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-35 \
  -DGGML_CPU_ARM_ARCH=armv8.6-a+dotprod+i8mm
cmake --build build-android -j"$(nproc)"
```

## 主机合成

```bash
mkdir -p ../assets/out
./build-host/examples/tts-bin --backend cpu --threads 3 \
  --model ../models/voxcpm1.5-0.5b-distill-unified-q4_0.gguf \
  --prompt-feat ../assets/out/zero_shot_prompt_feat.npz \
  --prompt-text "$(cat ../assets/zero_shot_prompt.txt)" \
  --timesteps 10 --enable-time-stretch --tempo 0.85 \
  --text '你好，欢迎体验端侧语音合成。' --seed 42 --out ../assets/out/tts.wav
```

默认合成使用 10 步、0.85 倍速。`--timesteps 0` 读取 GGUF 配置。`--disable-time-stretch` 关闭变速。速度范围为 0.75～1.00，1.00 跳过处理。`--raw-out` 可另存变速前的 WAV，路径须与 `--out` 不同。Android 可加 `--play` 边生成边播放。

## L2 与 L4 对拍

| 检查 | 通过条件 |
|---|---|
| L2 · `voxcpm-prefill-forward` | 检查 prefill 中间量、FSQ、双 KV 和首步衔接，退出码为 0。默认关闭 prefill 影子 |
| L4 · `tts-bin` | 日志同时出现 `[slice] prefix_cond ==`（cond0 通过）、`[m5] frame0: mu cos=` 数值 ≥ 0.999 和 `[tts]` 的 `stop=1`。 |

**换板、重新构建或更改影子配置后，先在目标设备用相同配置跑 L4。未通过的配置，其音频和 RTF 均无效。** 两块板均使用 CPU5～7、3 线程，AR 和 VAE 串行。

`--x0-dir` 指向原始 `captures/`，对拍默认输出原速音频。超过 `manifest.json` 的 `num_frames` 后会现场采样，提前回退则检查录制包是否缺帧。`--reference` 的波形相关性仅供参考。完整判据见[量化验收标准](../docs/quantization-qa.md#64-l4-闭环判据)。

### 影子权重开关（VOXCPM_LM_QC 等）

端侧 L4、合成和测速命令均显式设置 DiT、prefill 和 LM 开关。双 LM 单步将 MLP 转为 Q4_0，prefill 使用 Q8_0。
VoxCPM1.5 蒸馏版用 `VOXCPM_DIT_QC=cpu_q4 VOXCPM_DIT_QC_SCOPE=mlp`，精度保护使其只重排第 1～7 层的 21 个 Q8_0 SwiGLU 矩阵，44 个 F16 矩阵保持文件精度；设备日志须出现 `[LocDiT] … 候选=21` 与 `q8_copy=21`，且 `q4_copy`、`q8_to_q4`、`f16_to_q4`、`f16_to_q8` 均为 0（QCS8550 已核对）。**FP16 和保留 F16 分组的候选默认三开关全关。** 必须显式设置 `VOXCPM_PREFILL_QC=off VOXCPM_LM_QC=off`，避免重新量化。DiT 全 F16 时必须设置 `VOXCPM_DIT_QC=off`。仅上游保留 F16、蒸馏 DiT 仍为 P 布局的候选（如 QAT `fsq_lm10`）可单独启用 `VOXCPM_DIT_QC=cpu_q4 VOXCPM_DIT_QC_SCOPE=mlp`，须核对 `q8_copy=21`、转精度计数全零并复验同配置 L4 和开环。官方 DiT 不走蒸馏版的精度保护，`cpu_q4 + mlp` 会把全部 MLP 降为 Q4_0，用 `off`。`scripts/guard_*.sh`、`bench_rtf.sh`、`run_cpu.sh` 优先用 `model-export/.venv` 读取 `../models/$MODEL` 的蒸馏标记、文件类型、保留分组和 DiT 张量类型。请确保设备文件与主机同源。仅当主机文件缺失时才警告并按标准文件名回退，无法识别时退出。

四个脚本共用 [qc_env.sh](scripts/qc_env.sh)。覆盖优先级从高到低为 `QC_ENV` 中的 `VOXCPM_*` 赋值、`DIT_QC` 等短变量、`VOXCPM_*` 环境变量、模型默认值。首次上板先用 `DIT_QC=off` 对照，再按下文配置复验。只有相同配置通过 L4 才能用于合成和测速。官方 DiT 和保留 F16 候选的禁用项不可强开。

各阶段的预期日志、开关和层号过滤见[影子权重专题](../docs/shadow-weights.md)。

### 主机对拍

```bash
mkdir -p ../assets/out
./build-host/examples/voxcpm-prefill-forward --threads 3
./build-host/examples/tts-bin --backend cpu --threads 3 \
  --model ../models/voxcpm1.5-0.5b-distill-unified-q4_0.gguf \
  --prompt-feat ../assets/mock/prefill.npz --manifest ../assets/mock/manifest.json \
  --timesteps 10 --x0-dir ../assets/mock/captures --reference ../assets/mock/reference.wav \
  --out ../assets/out/l4.wav
```

## QCS8550 部署与合成

### QCS8550 同步文件与 L2

`rsync -aR` 保留目录结构，同时传输 `libggml-cpu.so.0` 符号链接及其目标。板端目标目录为 `~/code/voxcpm1.5-qcom/`。**`assets/mock/` 须单独用 `rsync -a --delete` 同步**：不带 `--delete` 会把上次录制中超出本批帧数的捕获文件 留在板上，L4 在录制末帧之后读到 `[1,64,2]` 的旧帧并因 `patch_size` 不符退出。

```bash
(
  cd .. &&
  b=inference/build-qcs8550 &&
  rsync -aR "$b"/examples/{tts-bin,voxcpm-prefill-forward} "$b"/ggml/src/libggml*.so* \
    models/{voxcpm1.5-0.5b-distill-unified-q4_0,voxcpm-tokenizer}.gguf \
    assets/out/zero_shot_prompt_feat.npz assets/zero_shot_prompt.txt qu:code/voxcpm1.5-qcom/ &&
  rsync -a --delete assets/mock/ qu:code/voxcpm1.5-qcom/assets/mock/
) &&
ssh qu 'cd ~/code/voxcpm1.5-qcom/inference && LD_LIBRARY_PATH=$PWD/build-qcs8550/ggml/src \
  OMP_NUM_THREADS=3 taskset -c 5-7 ./build-qcs8550/examples/voxcpm-prefill-forward \
  --model ../models/voxcpm1.5-0.5b-distill-unified-q4_0.gguf --threads 3'
```

### QCS8550 L4 对拍

L2 通过后执行以下命令，按[对拍判据](#l2-与-l4-对拍)核对日志。

```bash
ssh qu 'cd ~/code/voxcpm1.5-qcom/inference && LD_LIBRARY_PATH=$PWD/build-qcs8550/ggml/src \
  VOXCPM_LM_QC=cpu_q4 VOXCPM_LM_QC_SCOPE=mlp \
  VOXCPM_DIT_QC=cpu_q4 VOXCPM_DIT_QC_SCOPE=mlp VOXCPM_PREFILL_QC=cpu_q8 \
  OMP_NUM_THREADS=3 taskset -c 5-7 ./build-qcs8550/examples/tts-bin --backend cpu --threads 3 \
  --model ../models/voxcpm1.5-0.5b-distill-unified-q4_0.gguf \
  --prompt-feat ../assets/mock/prefill.npz --manifest ../assets/mock/manifest.json \
  --timesteps 10 --x0-dir ../assets/mock/captures --reference ../assets/mock/reference.wav \
  --out ../assets/out/qcs8550-l4.wav'
```

若首帧 mu cos 约为 0.21，在板端同一工作目录和库路径下运行 `ldd build-qcs8550/examples/tts-bin`，检查实际加载的 CPU 库是否包含 ARM Q8_0 余行加载修复。各线程的绑核见 `/proc/<pid>/task/*/status` 中的 `Cpus_allowed_list`。

### QCS8550 合成

L4 通过后合成，取回 WAV 并从主机日志计算单轮 RTF。

```bash
mkdir -p ../assets/out
run="qcs8550-$(date +%Y%m%d-%H%M%S)"
ssh qu bash -se -- "$run" >"../assets/out/$run.log" 2>&1 <<'BOARD' &&
cd ~/code/voxcpm1.5-qcom/inference
export LD_LIBRARY_PATH="$PWD/build-qcs8550/ggml/src"
export VOXCPM_LM_QC=cpu_q4 VOXCPM_LM_QC_SCOPE=mlp
export VOXCPM_DIT_QC=cpu_q4 VOXCPM_DIT_QC_SCOPE=mlp VOXCPM_PREFILL_QC=cpu_q8
OMP_NUM_THREADS=3 taskset -c 5-7 ./build-qcs8550/examples/tts-bin \
  --backend cpu --threads 3 --timesteps 10 --enable-time-stretch --tempo 0.85 \
  --model ../models/voxcpm1.5-0.5b-distill-unified-q4_0.gguf \
  --tokenizer ../models/voxcpm-tokenizer.gguf \
  --prompt-feat ../assets/out/zero_shot_prompt_feat.npz \
  --prompt-text "$(cat ../assets/zero_shot_prompt.txt)" \
  --text '你好，欢迎体验 VoxCPM 语音合成模型。' --seed 42 --out "../assets/out/$1.wav"
BOARD
rsync -a "qu:code/voxcpm1.5-qcom/assets/out/$run.wav" ../assets/out/ &&
awk -f scripts/rtf.awk "../assets/out/$run.log"
```

## SM6650 部署与合成

**自动部署会清空并重建主机 `inference/voxcpm-mp/` 和设备 `/data/local/tmp/voxcpm-mp/`。** 设备需支持 `adb root`。默认 `q4_0` 会在主机 L2 中止，且未通过 L4。另行准备通过主机 L2 和 L4 的候选后，执行 `MODEL=voxcpm1.5-0.5b-distill-unified-dit_fsq_lm10-f16-q4_0.gguf bash scripts/e2e.sh`。该候选在 SM6650 上仍须通过设备 L4，测速时也要传入同一 `MODEL`。[脚本](scripts/e2e.sh)负责编译、推送和 L4，通过后自动合成并取回音频。自动部署会在打包前执行主机 L2。设备 L2 按下面的手动流程操作。

### SM6650 手动部署与 L2

完成 [Android 交叉编译](#android--sm6650-交叉编译)后，在同一 Bash 会话中依次执行部署、L4 和合成命令，后续命令会复用 `dev` 和函数定义。

```bash
dev=/data/local/tmp/voxcpm-mp
adb shell "mkdir -p $dev/bin $dev/lib $dev/model $dev/out"
adb push build-android/examples/{tts-bin,voxcpm-prefill-forward} "$dev/bin/"
adb push build-android/ggml/src/libggml{,-base,-cpu}.so \
  "$HOME/android-ndk-r27d/toolchains/llvm/prebuilt/linux-x86_64/lib/clang/18/lib/linux/aarch64/libomp.so" "$dev/lib/"
adb push ../models/{voxcpm1.5-0.5b-distill-unified-q4_0,voxcpm-tokenizer}.gguf "$dev/model/"
adb shell "rm -rf $dev/mock" &&
adb push ../assets/mock ../assets/out/zero_shot_prompt_feat.npz ../assets/zero_shot_prompt.txt "$dev/"
adb shell "chmod +x $dev/bin/tts-bin $dev/bin/voxcpm-prefill-forward"
adb shell "cd $dev && LD_LIBRARY_PATH=lib OMP_NUM_THREADS=3 taskset e0 \
  ./bin/voxcpm-prefill-forward --model model/voxcpm1.5-0.5b-distill-unified-q4_0.gguf --mock-dir mock --threads 3"
```

### SM6650 L4 对拍

L2 通过后定义共用启动函数并跑 L4。Android 的 `taskset e0` 对应 CPU5～7。

```bash
run_sm6650_tts() {
  adb shell "cd $dev && LD_LIBRARY_PATH=lib OMP_NUM_THREADS=3 \
    VOXCPM_LM_QC=cpu_q4 VOXCPM_LM_QC_SCOPE=mlp \
    VOXCPM_DIT_QC=cpu_q4 VOXCPM_DIT_QC_SCOPE=mlp VOXCPM_PREFILL_QC=cpu_q8 \
    taskset e0 ./bin/tts-bin --backend cpu --threads 3 --timesteps 10 \
    --model model/voxcpm1.5-0.5b-distill-unified-q4_0.gguf --tokenizer model/voxcpm-tokenizer.gguf $1"
}
run_sm6650_tts '--prompt-feat mock/prefill.npz --manifest mock/manifest.json --x0-dir mock/captures --reference mock/reference.wav --out out/l4.wav'
```

### SM6650 合成

按[对拍判据](#l2-与-l4-对拍)确认 L4 通过后，在同一会话中执行。

```bash
run_sm6650_tts '--prompt-feat zero_shot_prompt_feat.npz --prompt-text "$(cat zero_shot_prompt.txt)" \
  --text "你好，欢迎体验端侧语音合成。" --seed 42 --enable-time-stretch --tempo 0.85 --out out/tts.wav' \
  >../assets/out/sm6650.log 2>&1 &&
adb pull "$dev/out/tts.wav" ../assets/out/sm6650.wav &&
awk -f scripts/rtf.awk ../assets/out/sm6650.log
```

## RTF 测量

固定克隆音色、文本、seed 和 `--timesteps 10 --enable-time-stretch --tempo 0.85`。**RTF = (prefill 耗时 + decode 耗时) / 变速后音频时长**，使用相同时间单位，排除加载、建图和预热。

- **QCS8550** 每轮重复执行完整的[合成命令块](#qcs8550-合成)，由 `run` 自动为音频和日志添加同一时间戳。2026-12-20 旧构建上 VoxCPM1.5 蒸馏版在役影子配置下示例短句的 [RTF 中位数为 2.287](../docs/architecture.md#74-qcs8550-复测记录voxcpm152026-12-20)（默认 `q4_0` 未通过 L4，仅作性能记录。DiT 332 ms/帧，九列回退 ggml），**未达实时**。板子持续负载后比冷启慢约 4.6%，空闲 10 分钟才恢复。比较两个配置时要交错运行，只报单轮时连同板温一起报告。
- **SM6650** 通过同配置 L4 后运行 `bash scripts/bench_rtf.sh 3`。脚本使用 `adb root`，切换到 performance，退出时恢复 walt。逐轮日志和音频保存在 `autoresearch/logs/`。另行记录温度，约 45 °C 以上可能降频。

`scripts/rtf.awk` 从单轮串行日志读取两段耗时和 `[audio]` 的 `output_s`。日志中的 `prefill+decoder` 使用原始音频时长，`RTF_output` 包含建图、预热和背压，均需与上述口径区分。并行 VAE 的 decoder 计时不可用。

多轮取中位数，报告该轮的板型、后端、绑核、线程数、影子配置、prefill、decode、合计、变速后音频时长和 RTF。

## DiT 九列矩阵乘法

QCS8550 三核上，P-smoke 候选开启双内核后，DiT 从 332.3 降至 108.2 ms/帧，克隆合成的 RTF 从 2.598 降至 1.419，仍未达到实时。

VoxCPM1.5 蒸馏版每步有 1 个条件位置、4 个前缀位置和 4 个带噪位置。用 `VOXCPM_DIT_MATMUL9` 选择这九列的矩阵乘法。该变量与影子开关独立，不能用它启用影子或改变精度。每次更改模式后都要重新建图。

| 模式 | F16 | 已重排的 Q8_0 |
|---|---|---|
| `off` | ggml | ggml REPACK |
| `f16` | FMLAL，5+4 列 | ggml REPACK |
| `q8` | ggml | I8MM + SDOT，融合 8+1 列 |
| `all` | FMLAL | I8MM + SDOT |

未设置或空值时，Linux QCS8550（`/sys/devices/soc0/machine` 为 `QCS_KALAMAP`）默认 `all`，Android、其他板型和无法识别的设备默认 `off`。无效值回退 ggml。`VOXCPM_DIT_FMLAL=off` 只禁用 F16 内核。CPU 能力、布局、形状或连续性不满足时按节点回退，官方双分支保持 ggml。

- P 布局在 `cpu_q4 + mlp` 精度保护下的预期日志为 `candidates F16=35 Q8_0=21`、`FMLAL=1 F16x9`、`I8MM=1 Q8_0x9`。另有 9 个 F16 顶层矩阵不参与。核对 `q8_copy=21`、转精度计数全零。全 F16 DiT 的三个影子开关全关，预期 `F16=56 Q8_0=0`。
- `VOXCPM_DIT_ROW_SPLIT` 的绑核条件和两窗校准见下文。F16 按行分配，日志为实际 K、M。Q8_0 每个任务单元写四行，用 K/32、M/4 登记，`k=32 m=1024` 与 `k=128 m=256` 的 bounds 乘 4 得实际输出行边界。六种形状独立定稿。核对 `cpu=5,6,7` 和分配状态。
- 开启 `VOXCPM_PROFILE_OPS=1` 并指定 `VOXCPM_PROFILE_OPS_CSV` 时，按 `custom:dit_fmlal_f16x9`、`custom:dit_pack_q8x9`、`custom:dit_i8mm_q8x9` 分析开销。正式 RTF 关闭画像和 trace。
- [专项检查](#qcs8550-专项检查)中 `dit-matmul9-test` 须报告 `FMLAL=1 I8MM=1` 和 72 组逐位一致。随后按[九列验收](../docs/quantization-qa.md#67-蒸馏-dit-专项验收)用同一二进制做四组对照，实测见[架构 §7.5](../docs/architecture.md#75-qcs8550-九列内核)。

### 输出行按核加权（VOXCPM_DIT_ROW_SPLIT）

九列内核把输出行切给各线程。三核性能不同（QCS8550 的 CPU7 约为 CPU5/6 的 1.7 倍）时，均分会让快核先结束、在屏障空等。`tts-bin` 在 Linux 上默认按下面的方式加权，输出逐位不变：

- **绑核**：串行 CPU 路径上，线程数为 2～8 且进程可用 CPU 数等于 `--threads` 时（如 `taskset -c 5-7` 加 `--threads 3`），按进程掩码建立 ggml `strict_cpu` 线程池，线程号与物理核一一对应。数量不一致时不绑核，内核均分，日志给出原因。OpenMP 在线程执行图计算前保存亲和性，计算结束后恢复。`--serial-vae` 跳过自动绑核和 Android 默认池。行分配线程池作用于整张图，只在有可用专用内核时才建立。
- **测量与分配**：每种 `W[K,M]` 形状先在均分下测各线程的每行耗时（至少 8 次调用且跨越 10 ms），按吞吐占比发布临时边界；再在临时边界下用同样长度的第二窗复测定稿。之后不再计时。份额夹在均分的 0.5～2 倍之间，夹取后重新归一。
- **回退均分**：`VOXCPM_DIT_ROW_SPLIT=off` 均分且不为行分配额外绑核（保留 Android 默认池），`even` 只绑核，`auto` 为 Linux 默认。未请求绑核、线程数不在 2～8 或与测量时不同、样本不足、测量窗内线程迁移或共用同一 CPU、预计收益不足 2% 时均分。线程数不在 2～8 时所有线程按同一规则均分，不读写测量状态。
- **核对**：`[dit-split] mode=auto pin_requested=1` 里的 `pin_requested` 只表示已请求绑核，不代表操作系统已绑核成功。线程→CPU 的实际映射只来自测量窗内每次内核入口处的采样，见收尾报告各形状的 `cpu=5,6,7`；未测量时不显示。收尾报告区分均分（附具体原因）、临时加权（第二窗测量中）和加权（定稿），边界只在加权状态下展示。

Android 默认 `off`。对比加权收益时使用 `even` 和 `auto`，两者使用同样的线程池。

### DiT 专项验收

改动 DiT 后，按[专项验收](../docs/quantization-qa.md#67-蒸馏-dit-专项验收)在两块板上分别回放同源参考。优化内核时还要比较加速开关前后的逐帧结果和 WAV。L4 的蒸馏 latent 对官方参考仅作诊断，不能代替同源回放。

交叉编译时加 `-DVOXCPM_BUILD_TESTS=ON`，完成对应板型的模型和库部署后执行以下专项检查。用 `dit-matmul9-test` 检查九列内核和 ggml 回退，用 `dit-row-split-test` 检查两窗校准与均分回退。

### QCS8550 专项检查

`dit_distill.npz` 保存 VoxCPM1.5 学生检查点的开环参考，`latent_ref` 形状为 `[N,64,4]`。N 取同批 `manifest.json` 的 `num_frames`。同源回放须使用对应的 1.5 蒸馏 GGUF，并按[专项验收](../docs/quantization-qa.md#67-蒸馏-dit-专项验收)核对完整帧序列。

逐步归因：设置 `VOXCPM_DIT_STEP_DUMP=<path>` 时 `voxcpm-dit-replay` 另把每帧每个 Euler 步更新后的 x 写成 `[N, 10, C·T]` F32（C 连续，与第三个参数的末步输出同布局），用于与 PyTorch 逐步轨迹比较；`UnifiedCFM::set_trace_steps` 收集这些中间张量。2026-12-20 录制中 VoxCPM1.5 P 布局的索引 13 偏差据此定位到量化权重矩阵乘入口的动态 Q8_0 激活量化，首偏离在第 6 步，见 [dit-qat 分析 §7.4](../dit-qat/docs/training-P-lr1e-6-degradation.md)。

QCS8550 的[同源开环回放命令](../docs/quantization-qa.md#41-蒸馏-dit-开环对拍)从仓库根目录执行。以下测试从主机 `inference/` 目录执行。

```bash
rsync -a build-qcs8550/examples/{dit-qc-test,dit-matmul9-test,dit-row-split-test} qu:code/voxcpm1.5-qcom/inference/build-qcs8550/examples/ &&
ssh qu 'cd ~/code/voxcpm1.5-qcom/inference && export LD_LIBRARY_PATH=$PWD/build-qcs8550/ggml/src OMP_NUM_THREADS=3 &&
  taskset -c 5-7 ./build-qcs8550/examples/dit-qc-test &&
  taskset -c 5-7 ./build-qcs8550/examples/dit-row-split-test &&
  taskset -c 5-7 ./build-qcs8550/examples/dit-matmul9-test'
```

### SM6650 专项检查

先按[导出说明](../model-export/README.md#蒸馏-dit-开环参考)核验同源参考，再运行测试和回放。

```bash
dev=/data/local/tmp/voxcpm-mp
adb push build-android/examples/{dit-qc-test,dit-matmul9-test,dit-row-split-test,voxcpm-dit-replay} "$dev/bin/" &&
adb push ../assets/mock/dit_distill.npz "$dev/mock/" &&
adb shell "cd $dev && export LD_LIBRARY_PATH=lib OMP_NUM_THREADS=3 &&
  taskset e0 ./bin/dit-qc-test && taskset e0 ./bin/dit-row-split-test && taskset e0 ./bin/dit-matmul9-test &&
  VOXCPM_DIT_QC=cpu_q4 VOXCPM_DIT_QC_SCOPE=mlp VOXCPM_PREFILL_QC=cpu_q8 \
  VOXCPM_LM_QC=cpu_q4 VOXCPM_LM_QC_SCOPE=mlp \
  taskset e0 ./bin/voxcpm-dit-replay model/voxcpm1.5-0.5b-distill-unified-q4_0.gguf mock/dit_distill.npz \
  > out/dit-sm6650.csv" &&
adb pull "$dev/out/dit-sm6650.csv" ../assets/out/
```
