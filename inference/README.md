# VoxCPM1.5 推理

支持 VoxCPM1.5 官方双分支和 CFG 单分支模型（含 CFG-PTQ 与 CFG-QAT）。两种结构均为 8 层 DiT，每个 patch 4 帧。用 `tts-bin` 克隆参考音色并合成 44.1 kHz PCM16 WAV。**本文所有命令都从 Linux 主机的 `inference/` 目录用 Bash 执行**，设备命令已包含 SSH 或 ADB。

> QCS8550 的 `run.sh` 和 `verify.sh` 默认使用 CFG-QAT P-full + A12 和 P1-D。直接运行 `tts-bin` 时，默认模型的影子权重仅开启 DiT MLP 重排。主机 L4 首帧 mu cos 为 0.999386，QCS8550 为 0.999335；旧部署 `dit_fsq_lm10` 已通过 SM6650 L4，首帧 mu cos 0.999301（2026-12-22），P-full + A12 于 2026-12-23 通过 SM6650 验收，首帧 mu cos 为 0.999489。基础量化策略 `q4_0` 的主机结果为 0.998857，低于 0.999，且未通过 L1 和主机 L2。详见[验收快照](../quantization/README.md#验收快照)。

| 目标 | 准备好输入后按顺序执行 | 主机输出（`../assets/out/`） |
|---|---|---|
| x86_64 开发验证 | [构建](#主机-x86_64) → [对拍](#主机对拍) → [主机合成](#主机合成) | `tts.wav`、`l4.wav` |
| QCS8550 · Ubuntu 22.04 | [交叉编译](#ubuntu--qcs8550-交叉编译) → [部署和 L2](#qcs8550-部署与合成) → [L4](#qcs8550-l4-对拍) → [合成](#qcs8550-合成) | `qcs8550-<时间戳>.wav`、同名 `.log` |
| SM6650 · Android 16 | [自动部署](#sm6650-部署与合成)或[交叉编译](#android--sm6650-交叉编译) → [手动部署和 L2](#sm6650-手动部署与-l2) → [L4](#sm6650-l4-对拍) → [合成](#sm6650-合成) | 自动生成 `tts-cpu.wav`，手动生成 `sm6650.wav` |

性能测试见 [RTF 测量](#rtf-测量)。修改推理代码前阅读[运行时约束](../docs/architecture.md#6-推理运行时)和[开发规则](../AGENTS.md)。推理与量化各自维护 ggml，禁止互换或单向同步。

## 流式输出与回归

主机合成或设备克隆命令中，把 `--out tts.wav` 换成 `--pcm-f32 PATH` 即可逐块写文件或命名管道。输出为 44.1 kHz 单声道、本机字节序 float32，无 WAV 头。默认仍做 Sonic 变速，原速请传 `--disable-time-stretch`。该模式与 `--out`、`--raw-out`、`--reference`、`--play` 互斥。使用 `PcmSink` 时由调用方提供消费者。开启 `VOXCPM_PIPELINE_TRACE` 会按帧保存诊断数据，需单独核算。

双端配方、回退、压力测试和证据路径见 [双板流式推理验收](../docs/performance-and-acceptance.md#双板流式推理验收)。

## 准备输入

| 用途 | 所需文件 |
|---|---|
| 所有流程 | 按[导出与量化说明](../README.md)准备 `../models/voxcpm1.5-0.5b-cfg-qat-P-full-fsq_mat19_gptq149_a12.gguf` 和 `../models/voxcpm-tokenizer.gguf` |
| 克隆合成与测速 | `../assets/out/zero_shot_prompt_feat.npz`（`prompt_feat` 为 `[T_a,4,64]`）和匹配的转写 `../assets/zero_shot_prompt.txt` |
| L2、L4 对拍 | 原始 `../assets/mock/` 整包，含 `prefill.npz`、`manifest.json`、`reference.wav` 和完整的 `captures/` |

### 生成参考音色特征

推理库只加载统一 GGUF 中的 AudioVAE 解码器，主机和端侧推理均读取预先生成的参考特征。首次使用或更换音色时，在主机上用 AudioVAE 编码 `../assets/zero_shot_prompt.wav`。已有匹配的 NPZ 和转写时可跳过。下面的子 Shell 退出后会回到 `inference/`。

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

在 `inference/` 下执行 `./run_tests.sh` 运行日常回归。真实模型集成和 VAE 逐位对照见[测试说明](unit-test-plan.md)。x86 主机跳过 I8MM 影子派生，端侧需独立验证。

### Ubuntu / QCS8550 交叉编译

主机需安装 AArch64 交叉编译器和 rsync，且能用 `ssh qu` 登录开发板。

```bash
cmake -B build-qcs8550 -DCMAKE_BUILD_TYPE=Release -DVOXCPM_BUILD_TESTS=ON \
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

先通过下方[主机对拍](#主机对拍)，再用相同模型和影子配置合成。

```bash
mkdir -p ../assets/out
VOXCPM_PREFILL_QC=off VOXCPM_LM_QC=off VOXCPM_DIT_QC=cpu_q4 VOXCPM_DIT_QC_SCOPE=mlp \
./build-host/examples/tts-bin --backend cpu --threads 3 \
  --model ../models/voxcpm1.5-0.5b-cfg-qat-P-full-fsq_mat19_gptq149_a12.gguf \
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

`tts-bin` 只对默认部署产物开启 DiT MLP 重排（P 布局，`cpu_q4 + mlp`），Prefill 和 LM 影子关闭；其余模型（官方版、保留 F16 的候选、改名或复制的部署产物）三项影子均关闭，须显式开启。P 布局的 CFG 单分支模型仅可重排已有的 21 个 Q8_0，须核对 `q8_copy=21` 且转精度计数全零。各模型的[配置与日志](../docs/shadow-weights.md#在役配置与日志)须与 L4 一致。

`scripts/guard_*.sh`、`bench_rtf.sh`、`run_cpu.sh` 优先用 `model-export/.venv` 读取 `../models/$MODEL` 的 CFG 单分支标记、文件类型、保留分组和 DiT 张量类型。请确保设备文件与主机同源。仅当主机文件缺失时才警告并按标准文件名回退，无法识别时退出。

这些脚本共用 [qc_env.sh](scripts/qc_env.sh)。脚本把解析结果写入 `QC_ARGS`，保留原始输入供切换模型时复用。覆盖优先级从高到低为 `QC_ENV` 中的 `VOXCPM_*` 赋值、`DIT_QC` 等短变量、`VOXCPM_*` 环境变量、模型默认值。首次上板先用 `DIT_QC=off` 对照，再按下文配置复验。只有相同配置通过 L4 才能用于合成和测速。官方 DiT 和保留 F16 候选的禁用项不可强开。

### 主机对拍

```bash
mkdir -p ../assets/out
export VOXCPM_PREFILL_QC=off VOXCPM_LM_QC=off VOXCPM_DIT_QC=cpu_q4 VOXCPM_DIT_QC_SCOPE=mlp
./build-host/examples/voxcpm-prefill-forward --threads 3 --model ../models/voxcpm1.5-0.5b-cfg-qat-P-full-fsq_mat19_gptq149_a12.gguf
./build-host/examples/tts-bin --backend cpu --threads 3 \
  --model ../models/voxcpm1.5-0.5b-cfg-qat-P-full-fsq_mat19_gptq149_a12.gguf \
  --prompt-feat ../assets/mock/prefill.npz --manifest ../assets/mock/manifest.json \
  --timesteps 10 --x0-dir ../assets/mock/captures --reference ../assets/mock/reference.wav \
  --out ../assets/out/l4.wav
```

## QCS8550 部署与合成

### 使用预设

在主机 `inference/` 目录运行。先完成[交叉编译](#ubuntu--qcs8550-交叉编译)，准备同源 GGUF、分词器、完整 mock、克隆音色特征与转写。主机用 `model-export/.venv` 读取 GGUF，板端只需 Bash 和 Ubuntu 系统工具。默认 P1-D 和其他性能预设还需要启用 `-DVOXCPM_BUILD_TESTS=ON` 构建、准备 `../assets/mock/references/cfg-qat/P-full/dit.npz`，见 [P0 复验](#p0-复验)。

| 预设 | 模型 | 使用场景 |
|---|---|---|
| `deploy`（别名 `pfull-a12`） | `P-full-fsq_mat19_gptq149_a12` | 旧部署配方，仅重排 DiT MLP，含 QAT 教师参考开环 |
| `a12` | `dit_fsq_mat19_gptq149_a12` | 原版 CFG-PTQ 回退，三影子关闭 |
| `reference`（R0） | P-full + A12 | 九列双内核，同模型回退和数值对照 |
| `baseline`（AB） | 同上 | A4 和 B4 联合优化，作为性能基线 |
| `fast`（P1A 或 P1-A） | 同上 | AB 加转置卷积 Q8 Lane，仅用于实验 |
| `P1B`（P1-B） | 同上 | P1-A 加 FeatEncoder 五列 Q8_0 内核，仅用于实验 |
| `P1C`（P1-C） | 同上 | P1-B 加 DiT 九列 F16 激活共享与交错打包，仅用于实验 |
| `P1D`（P1-D） | 同上 | **默认**，P1-C 加 DiT 九列 Q8_0 激活共享和 SwiGLU 融合 |

```bash
bash scripts/profile.sh --list                     # 离线输出全部配置的 TSV 对照表
bash scripts/profile.sh P1D                       # 查看模型与完整开关
bash scripts/run.sh --profile R0                  # 同模型回退，仅本次生效
bash scripts/run.sh --text '你好，欢迎体验语音合成。'
bash scripts/verify.sh                           # 默认验证 R0 和 P1-D
bash scripts/bench.sh --profiles AB,P1D --rounds 5
bash scripts/bench.sh --profiles R0,A4,B4,AB,P1A
```

[预设定义](scripts/profile.sh)在独立进程内清除外部 `VOXCPM_*` 覆盖，固定九列 `all`、行分配 `auto`。直接调用 `tts-bin` 和原有手动流程仍沿用各自默认值。合成和验收默认 `P1D`，会先运行 R0 和 P1-D 的完整验收，默认输出为 `P1D/output.wav`，测速默认 AB、P1A 各五轮。轮数用正奇数，按 RTF 选取中位轮。仅需验收的 R0 不参与计时，显式列入时才计时。不同模型分开运行。

需要分开验收和测速时，先运行 `bash scripts/verify.sh --profiles AB,P1D`，再将返回的目录名传给 `bash scripts/bench.sh --profiles AB,P1D --reuse profiles-XXXXXXXX`。默认每次重新验收。显式复用只接受同一板端启动期间通过的 verify，核对有序验收组、构建、脚本、模型、完整 mock、固定文本、音色与验收产物哈希。任何不匹配都会中止，去掉 `--reuse` 可重新验收。每轮计时仍检查实际路径、行分配和 WAV。

三个主机入口都通过 `ssh qu` 在 `~/code/voxcpm1.5-qcom/profiles-XXXXXXXX/` 创建独立目录，同步模型、动态库及链接目标、输入与脚本。同步使用 rsync 硬链接复用板端根目录或最近一次同模型成功部署中内容和属性一致的文件。请勿原地修改部署文件。板端串行执行，先通过同配置 L2 和 L4，再进行合成或计时。性能组还要用 P-full 自身的 FP32 参考通过开环、克隆帧哈希、WAV 和并行 VAE 对照。测速要求 CPU5～7 已设为 performance。原版 a12 核对 4 种形状，deploy 和性能组 核对 6 种，均检查实测 CPU 和加权边界。

主机自动取回 `../assets/out/profiles-XXXXXXXX/`，板端保留对应目录。先检查 `status` 为 `PASS`。配置表在 `profiles.tsv`，构建与模型 SHA-256 在 `checksums`，逐组验收在 `acceptance.txt`。合成音频在 `<组名>/output.wav`，测速中位轮在 `summary.tsv`，每轮保留日志、WAV、温度、频率和行分配。失败时检查 `run.log` 与对应组的日志。找不到可用的 CPU 热区或温度读数无效时测速失败。手动核对行分配时先 `source scripts/profile.sh && load_profile deploy`，再运行 `awk -v shapes="$dit_shapes" -f scripts/p0_split.awk ../results/deploy/short-r3.log`。性能组用实际组名调用 `load_profile`（如 `P1A`），预期形状来自预设声明表，不从日志推断。

2026-12-22 的三模型试听目录在 QCS8550 的 `~/code/voxcpm1.5-qcom/deploy-pfull-QNA63nH0/`。在该目录运行 `./tts.sh '你好，欢迎体验语音合成。' output.wav` 默认使用 P-full + A12。也可在文本前显式传入 `a12`、`pfull` 或 `pfull-a12`。新部署使用上方仓库脚本。

以下手动步骤可单独用于定位。

### QCS8550 同步文件与 L2

`rsync -aR` 保留目录结构，同时传输 `libggml-cpu.so.0` 符号链接及其目标。板端目标目录为 `~/code/voxcpm1.5-qcom/`。同步 `assets/mock/` 时 `--delete` 会删除板端该目录内多余的文件，避免混入其他批次的捕获帧。

```bash
(
  cd .. &&
  b=inference/build-qcs8550 &&
  rsync -aR "$b"/examples/{tts-bin,voxcpm-prefill-forward} "$b"/ggml/src/libggml*.so* \
    models/{voxcpm1.5-0.5b-cfg-qat-P-full-fsq_mat19_gptq149_a12,voxcpm-tokenizer}.gguf \
    assets/out/zero_shot_prompt_feat.npz assets/zero_shot_prompt.txt qu:code/voxcpm1.5-qcom/ &&
  rsync -a --delete assets/mock/ qu:code/voxcpm1.5-qcom/assets/mock/
) &&
ssh qu 'cd ~/code/voxcpm1.5-qcom/inference && LD_LIBRARY_PATH=$PWD/build-qcs8550/ggml/src \
  OMP_NUM_THREADS=3 taskset -c 5-7 ./build-qcs8550/examples/voxcpm-prefill-forward \
  --model ../models/voxcpm1.5-0.5b-cfg-qat-P-full-fsq_mat19_gptq149_a12.gguf --qc off --threads 3'
```

### QCS8550 L4 对拍

L2 通过后执行以下命令，按[对拍判据](#l2-与-l4-对拍)核对日志。

```bash
ssh qu 'cd ~/code/voxcpm1.5-qcom/inference && LD_LIBRARY_PATH=$PWD/build-qcs8550/ggml/src \
  VOXCPM_PREFILL_QC=off VOXCPM_LM_QC=off VOXCPM_DIT_QC=cpu_q4 VOXCPM_DIT_QC_SCOPE=mlp \
  OMP_NUM_THREADS=3 taskset -c 5-7 ./build-qcs8550/examples/tts-bin --backend cpu --threads 3 \
  --model ../models/voxcpm1.5-0.5b-cfg-qat-P-full-fsq_mat19_gptq149_a12.gguf \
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
export VOXCPM_PREFILL_QC=off VOXCPM_LM_QC=off VOXCPM_DIT_QC=cpu_q4 VOXCPM_DIT_QC_SCOPE=mlp
OMP_NUM_THREADS=3 taskset -c 5-7 ./build-qcs8550/examples/tts-bin \
  --backend cpu --threads 3 --timesteps 10 --enable-time-stretch --tempo 0.85 \
  --model ../models/voxcpm1.5-0.5b-cfg-qat-P-full-fsq_mat19_gptq149_a12.gguf \
  --tokenizer ../models/voxcpm-tokenizer.gguf \
  --prompt-feat ../assets/out/zero_shot_prompt_feat.npz \
  --prompt-text "$(cat ../assets/zero_shot_prompt.txt)" \
  --text '你好，欢迎体验 VoxCPM 语音合成模型。' --seed 42 --out "../assets/out/$1.wav"
BOARD
rsync -a "qu:code/voxcpm1.5-qcom/assets/out/$run.wav" ../assets/out/ &&
awk -f scripts/rtf.awk "../assets/out/$run.log"
```

## SM6650 部署与合成

**自动部署会清空并重建主机 `inference/voxcpm-mp/` 和设备 `/data/local/tmp/voxcpm-mp/`。** 设备需支持 `adb root`。默认 `q4_0` 会在主机 L2 中止，且未通过 L4。准备好 P-full + A12 后，执行 `bash scripts/e2e.sh`；如需复验旧部署 `dit_fsq_lm10`，显式传 `MODEL=voxcpm1.5-0.5b-cfg-k12_single_v1-dit_fsq_lm10.gguf`（该候选已于 2026-12-22 在 SM6650 通过设备 L2 和 L4）。P-full + A12 在 SM6650 上仍须通过设备 L4，测速时也要传入同一 `MODEL`。[脚本](scripts/e2e.sh)负责编译、推送和 L4，通过后自动合成并取回音频。自动部署会在打包前执行主机 L2。设备 L2 按下面的手动流程操作。

### SM6650 手动部署与 L2

完成 [Android 交叉编译](#android--sm6650-交叉编译)后，在同一 Bash 会话中依次执行部署、L4 和合成命令，后续命令会复用 `dev` 和函数定义。

```bash
dev=/data/local/tmp/voxcpm-mp
adb shell "mkdir -p $dev/bin $dev/lib $dev/model $dev/out"
adb push build-android/examples/{tts-bin,voxcpm-prefill-forward} "$dev/bin/"
adb push build-android/ggml/src/libggml{,-base,-cpu}.so \
  "$HOME/android-ndk-r27d/toolchains/llvm/prebuilt/linux-x86_64/lib/clang/18/lib/linux/aarch64/libomp.so" "$dev/lib/"
adb push ../models/{voxcpm1.5-0.5b-cfg-qat-P-full-fsq_mat19_gptq149_a12,voxcpm-tokenizer}.gguf "$dev/model/"
adb shell "rm -rf $dev/mock" &&
adb push ../assets/mock ../assets/out/zero_shot_prompt_feat.npz ../assets/zero_shot_prompt.txt "$dev/"
adb shell "chmod +x $dev/bin/tts-bin $dev/bin/voxcpm-prefill-forward"
adb shell "cd $dev && LD_LIBRARY_PATH=lib OMP_NUM_THREADS=3 taskset e0 \
  ./bin/voxcpm-prefill-forward --model model/voxcpm1.5-0.5b-cfg-qat-P-full-fsq_mat19_gptq149_a12.gguf --mock-dir mock --qc off --threads 3"
```

### SM6650 L4 对拍

L2 通过后定义共用启动函数并跑 L4。Android 的 `taskset e0` 对应 CPU5～7。

```bash
run_sm6650_tts() {
  adb shell "cd $dev && LD_LIBRARY_PATH=lib OMP_NUM_THREADS=3 \
    VOXCPM_PREFILL_QC=off VOXCPM_LM_QC=off VOXCPM_DIT_QC=cpu_q4 VOXCPM_DIT_QC_SCOPE=mlp \
    taskset e0 ./bin/tts-bin --backend cpu --threads 3 --timesteps 10 \
    --model model/voxcpm1.5-0.5b-cfg-qat-P-full-fsq_mat19_gptq149_a12.gguf --tokenizer model/voxcpm-tokenizer.gguf $1"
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

- **QCS8550** 每轮重复执行完整的[合成命令块](#qcs8550-合成)，由 `run` 自动为音频和日志添加同一时间戳。交错运行两组配置，并记录板温。
- **SM6650** 通过同配置 L4 后运行 `MODEL=voxcpm1.5-0.5b-cfg-qat-P-full-fsq_mat19_gptq149_a12.gguf bash scripts/bench_rtf.sh 3`；复测旧部署 `dit_fsq_lm10` 时把 `MODEL` 换成对应文件名。脚本使用 `adb root`，切换到 performance，退出时恢复 walt。逐轮日志和音频保存在 `autoresearch/logs/`。另行记录温度，约 45 °C 以上可能降频。P0 开关经 `QC_ENV` 传入；九列内核不在 `QC_ENV` 白名单内，比较 `VOXCPM_DIT_MATMUL9=f16` 时在 `adb shell` 命令前直接设置该环境变量，每组先过同配置 L4。2026-12-22 以 `dit_fsq_lm10` 三轮中位数：常规部署 9.839279 / 9.598309，九列 `f16` 2.536036 / 2.302113，A4 + 九列 `f16` 2.218247 / 2.132443（短句 / 长句），见[SM6650 复测](../docs/performance-and-acceptance.md#sm6650-复测2026-12-22)。

`scripts/rtf.awk` 从单轮串行日志读取两段耗时和 `[audio]` 的 `output_s`。日志中的 `prefill+decoder` 使用原始音频时长，`RTF_output` 包含建图、预热和背压，均需与上述口径区分。并行 VAE 的 decoder 计时不可用。

多轮取中位数，报告该轮的板型、后端、绑核、线程数、影子配置、prefill、decode、合计、变速后音频时长和 RTF。

## Prefill 和 AudioVAE 实验开关

[C++ 和脚本共用的枚举表](src/p0-options.def)列出可选模式，非法值会终止运行。L2 的 `VOXCPM_PREFILL_DUMP` 是本地文件路径，不通过设备 `QC_ENV` 下发。预热或尾块借用不同线程数的 AR 线程池时，逐点矩阵使用原权重，重排 Q8 由自定义算子按实际线程数选择归约。

所有新增路径均须显式开启。原有 `cpu_q8` 会转换 F16，保留 F16 的模型继续禁用它。仅在验证同精度重排时可显式选择 `repack_only`，并固定 `VOXCPM_LM_QC=off`。P-full + A12 的 DiT 单独使用 `cpu_q4 + mlp`，仍需核对 21 个 Q8_0 和零转精度。

| 选项 | 行为与核对方法 |
|---|---|
| `VOXCPM_PREFILL_AUDIO_ONLY=on` | 建图前检查掩码及文本区特征。只编码连续音频后缀，遇到分块归约变化时保留必要的零列。检查 `encoded`、`columns` 及两个投影各自的 `pad`。 |
| `VOXCPM_PREFILL_QC=repack_only` | 仅复制已有的连续二维 Q8_0，沿用 scope 和层过滤。L2 命令对应 `--qc repack_only`。核对各模块 `q8_copy`、转精度计数、`paired`、`fallback-reduction` 和释放量。 |
| `VOXCPM_PREFILL_FMLAL=on` | 仅 BaseLM 序列投影使用 FMLAL，四列一组，共享同源激活转换。P-full + A12 应命中 19 个矩阵（gate/up 4、o 2、k/v 9、down 4），共享输入后转换 17 次。 |
| `VOXCPM_VAE_REPACK=q8\|q4\|all` | 选择五个转置卷积、16 个逐点卷积或二者。奇数列 W_cat 用兼容单行归约的 SDOT。核对 `vae_q8_sdot`、`pointwise`、重排字节及实际回退。 |
| `VOXCPM_VAE_Q8_LANE=on` | P1-A 实验。显式开启要求 I8MM、CPU_REPACK 和所有转置卷积层符合布局要求，否则派生失败。与 `VOXCPM_VAE_REPACK=q8` 或 `all` 配合，用四行、每行四字节交错的 W_cat 和按通道广播的 SDOT。预热与稳态共应记录 10 条 `vae_q8_sdot ... lane=1`，画像中为 `custom:vae_q8_lane`。默认关闭。 |
| `VOXCPM_VAE_STREAM_DW=on` | 在残差深度卷积中分开读取当前块和历史。预热和稳态图均应记录 `stream_dw=15 sites=21`。 |
| `VOXCPM_VAE_FUSE=on` | 增量图融合逐点偏置与残差、转置卷积重叠相加与偏置。预热和稳态图各应记录 `fuse residual=15 overlap=5`。 |

以上开关均接受 `off`。ggml 0.22 在 ARM 上按输出行数、列数和线程数分块。单行和双行点积的浮点归约顺序不同。例如三线程下，128 行、10 列的 K/V 投影按 43、43、42 行分块，前两块用单行，末块用双行。Prefill 遇到这种混合分块时保留原权重，裁剪时向前补齐到可复现全长归约的后缀。VAE 的 Q8 兼容内核按实际行块和列块选择归约。四列还会进入当前 ggml 要求列数大于四的 GEMM4V 内核，因此只在安全形状使用通用 REPACK。兼容内核的逐块乘加与 ggml 同用 `vmlaq` 内建函数并沿用编译器默认收缩：NDK clang 会把 ggml 的 `vmla` 融合为 FMLA，为该文件单独关闭收缩会使二者差 1 ulp（[D14](../docs/architecture.md#8-设计决策记录)）。主机无 I8MM 时验证回退和切片、历史读取；有 I8MM 的板端还须通过 `prefill-matmul-test`、`vae-repack-test` 和 `vae-stream-kernel-test`，见 [SM6650 专项检查](#sm6650-专项检查)。

### P0 复验

启用 `VOXCPM_BUILD_TESTS`。日常 CTest 包含五个 P0 测试。矩阵测试包含 Q8_0 的 1024×128 投影，覆盖 10、14、16、20、110 列及双线程和三线程。传入 `full` 展开全尺寸，流式测试传入同源 GGUF 对照每次聚合 1、2、3、5 个 patch 的 21 处状态和 F32 PCM。普通 L2 保留所有原有门槛，紧凑模式额外计算全长编码器并逐位比较有效列。因此 **L2 的 compute 时间不能用作紧凑路径的性能数据**。设置 `VOXCPM_PREFILL_DUMP=文件路径` 写出本机字节序的对照数据，同一构建不同配置用 `cmp` 比较，包含有效编码列、全长回混和隐藏状态、FSQ、双 KV、首步衔接和 mu。加 `--no-golden` 时只转储 prefill 图输出，省略双 KV 和首步衔接。两种布局分别比较。

脚本另对照并行 VAE 的 WAV，并用 PCM 集成测试强制预热和尾块切换线程池。每轮计时保存 `.split` 日志，须包含六个形状的加权边界和 CPU5～7 的实测映射。缺失或回退时写入 `.excluded` 并停止汇总，重测后再比较。

[板端脚本](scripts/p0_qcs8550.sh)与常规部署共用 P-full + A12。R0 使用与 deploy 相同的开关，增加逐位对照。脚本对短句和长句的验证轮及每个计时轮检查实际路径。A4、AB 要求编码器主干 110 列命中重排、down 和两套 LM 回退，B2、B12、B4、AB 要求预热与稳态共 32 次逐点重排命中。下例从仓库根目录运行。先按[开环说明](../docs/quantization-qa.md#67-cfg-单分支-dit-专项验收)核对 `assets/mock/references/cfg-qat/P-full/dit.npz`。该参考随 mock 同步。deploy 的 QAT 教师参考单独保留。

```bash
set -euo pipefail
remote="code/voxcpm1.5-qcom/p0-$(date +%Y%m%d-%H%M%S)"
source config/model-defaults.env
model=$CFG_DEPLOY
ssh qu "mkdir -p '$remote/assets'"
rsync -aR config/model-defaults.env "models/$model" models/voxcpm-tokenizer.gguf assets/mock \
  assets/out/zero_shot_prompt_feat.npz assets/zero_shot_prompt.txt \
  inference/build-qcs8550/examples/{tts-bin,voxcpm-prefill-forward,voxcpm-dit-replay,*-test} \
  inference/build-qcs8550/ggml/src/libggml*.so* \
  inference/scripts/{p0_qcs8550.sh,board.sh,profile.sh,lib,rtf.awk,p0_split.awk} "qu:$remote/"
ssh qu "cd '$remote/inference' && bash scripts/p0_qcs8550.sh A4 B4 AB"
rsync -a "qu:$remote/results/" assets/out/p0/results/
```

脚本先跑 R0。可选 A1、A2、A3 分别为序列重排、FMLAL、音频后缀，A4 为三项组合。B1、B2、B3 分别为转置卷积、逐点卷积、历史分读，B12 为前两项，B4 为三项组合并开启两处融合。AB 同时启用 A4 和 B4。逐组检查 L2、L4、同源开环、克隆长短句的帧哈希和 WAV 后，单独画像，再轮换顺序各跑五轮。查看 `short-rtf.txt` 和 `long-rtf.txt` 的第三行，并核对计时日志和温度。见[板端验证记录](../docs/performance-and-acceptance.md#p0-性能基线)。

### P1-A 转置卷积复验

按上方 P0 步骤同步到独立目录。将板端命令改为 `bash scripts/p0_qcs8550.sh AB P1A`，保留 R0 数值对照，只对 AB 和 P1A 交错计时。P1A 仅在 AB 上增加 `VOXCPM_VAE_Q8_LANE=on`。检查 `vae-repack.log`、`vae-stream-lane.log`、两组的 `profile.csv` 和五轮计时。短句的五层转置卷积耗时取 `vae_steady` 下对应自定义算子的 `total_ms` 之和除以实际帧数（本轮 P-full + A12 为 27），预热单列。见[P-full + A12 复测](../docs/performance-and-acceptance.md#p-full--a12-的-p1-a-验收2026-12-22)。

新布局在模型派生阶段生成，保留原有 Q8_0 尺度和量化字节。每组四行、每行 32 个值共占 136 字节，使用 I8 张量保存整组原始字节，避免通用矩阵乘误读。运行时每条 SDOT 将激活的同一个四字节片段广播给四行。奇数列保留四路部分和与奇偶块的分别归约，偶数列按 ggml 实际分块选用单行或双行归约。无 I8MM 的主机走原路径。

### P1-B FeatEncoder 五列复验

在 `inference/` 运行 `bash scripts/bench.sh --profiles P1A,P1B --rounds 5`。脚本同时用 R0 做数值对照。P1-B 仅增加 `VOXCPM_FEAT_MATMUL5=on`，直接运行时默认关闭。先重新构建含测试的整套 QCS8550 程序，确认 `feat-matmul5-test` 通过，L4、克隆与计时日志均有 `[FeatEnc] matmul5 q8=56 packs=32`。从 `[feat per-frame]` 读取每次调用耗时，最后一个 patch 停止后不再运行编码器。

AR 单步的 CLS 和 4 个 latent 帧组成五列。八层各有七个 Q8_0 投影，Q/K/V 与 Gate/Up 各自共享激活，连同 O 和 Down 每层量化四次。五列共读原始权重，按 ggml 单行 SDOT 的奇偶块和四通道顺序归约。只读同形状 DiT 已定稿的输出行边界，未定稿或线程数不匹配时均分。Prefill、非连续输入、非 Q8_0 权重及不支持 ARM DotProd 的设备仍走 ggml。

### P1-C DiT 九列 F16 复验

在 `inference/` 下重新构建带测试的 QCS8550 程序，运行 `bash scripts/bench.sh --profiles P1B,P1C --rounds 5`。两组均以 R0 为数值对照。P1-C 仅增加 `VOXCPM_DIT_F16_PACK9=on`，默认关闭。须同时启用九列 F16 路径，L4 和每轮计时日志应有 `[LocDiT] F16x9 pack9=on`。

P1-C 用 NEON 将同一输入向量化转换为 F16。每层 Q/K/V 共用一次转换，第 0 层的 F16 Gate/Up 共用另一次。P-full 每次 DiT 前向有 35 个九列 F16 投影，转换降至 18 次。K=1024 保持列连续，K=4096 按 5+4 列分组，每组交错存放各列连续 8 个值。权重布局、四路 F32 归约和行分配不变。静态图的打包节点由 arena 分配，不跨图复用。画像中比较 `custom:dit_pack_f16x9` 与原 `CPY`，并单列 `custom:dit_fmlal_f16x9`。

### P1-D DiT 九列 Q8 融合复验

在 `inference/` 重新构建含测试的 QCS8550 程序，运行 `bash scripts/bench.sh --profiles AB,P1C,P1D --rounds 5`。R0 做数值对照，AB 是性能基线，P1-C 用来测量本轮增益。P1-D 仅在 P1-C 上增加 `VOXCPM_DIT_Q8_FUSE9=on`，直接运行 `tts-bin` 时默认关闭。核对 L4 和每个计时日志中的 `I8MM=1 Q8_0x9 fuse9=on shared=gate,up swiglu_pack=on`。Q8 九列未启用、输入不满足连续九列或同层三个投影未全部命中受保护重排时，沿用原图。

P-full 的第 1～7 层共用每层 Gate 和 Up 的输入量化结果。Down 输入按 128 个值调用当前 ggml 的 `ggml_vec_swiglu_f32`，直接按 32 个值一块量化，省去完整的 SwiGLU 输出张量。九列按两列一组，最后一列配零列，使用 SMMLA。前八列在所有块累加完成后才整理成列主序，保持原有每块缩放和 F32 累加顺序。权重沿用 `q8_0_4x8`，没有额外影子。独立画像中每次 DiT 前向应有 7 次 `custom:dit_pack_pairs9`、7 次 `custom:dit_swiglu_pack9`、21 次 `custom:dit_i8mm_pairs9`，第 0 层仍走 F16。

## DiT 九列矩阵乘法

2026-12-21 的历史实验中，QCS8550 三核上 P-smoke 候选开启双内核后，DiT 从 332.3 降至 108.2 ms/帧，克隆合成的 RTF 从 2.598 降至 1.419，仍未达到实时。

VoxCPM1.5 CFG 单分支模型每步有 1 个条件位置、4 个前缀位置和 4 个带噪位置。用 `VOXCPM_DIT_MATMUL9` 选择这九列的矩阵乘法。该变量与影子开关独立，不能用它启用影子或改变精度。每次更改模式后都要重新建图。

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
- [专项检查](#qcs8550-专项检查)中 `dit-matmul9-test` 须报告 `FMLAL=1 I8MM=1` 和原有 72 组、F16 打包 48 组、融合 MLP 12 组逐位一致。随后按[九列验收](../docs/quantization-qa.md#67-cfg-单分支-dit-专项验收)用同一二进制做四组对照，实测见[架构 §7.5](../docs/architecture.md#75-qcs8550-九列内核)。

### 输出行按核加权（VOXCPM_DIT_ROW_SPLIT）

九列内核把输出行切给各线程。三核性能不同（QCS8550 的 CPU7 约为 CPU5/6 的 1.7 倍）时，均分会让快核先结束、在屏障空等。`tts-bin` 在 Linux 上默认按下面的方式加权，输出逐位不变：

- **绑核**：串行 CPU 路径上，线程数为 2～8 且进程可用 CPU 数等于 `--threads` 时（如 `taskset -c 5-7` 加 `--threads 3`），按进程掩码建立 ggml `strict_cpu` 线程池，线程号与物理核一一对应。数量不一致时不绑核，内核均分，日志给出原因。OpenMP 在线程执行图计算前保存亲和性，计算结束后恢复。`--serial-vae` 跳过自动绑核和 Android 默认池。行分配线程池作用于整张图，只在有可用专用内核时才建立。
- **测量与分配**：每种 `W[K,M]` 形状先在均分下测各线程的每行耗时（至少 8 次调用且跨越 10 ms），按吞吐占比发布临时边界；再在临时边界下用同样长度的第二窗复测定稿。之后不再计时。份额夹在均分的 0.5～2 倍之间，夹取后重新归一。
- **回退均分**：`VOXCPM_DIT_ROW_SPLIT=off` 均分且不为行分配额外绑核（保留 Android 默认池），`even` 只绑核，`auto` 为 Linux 默认。未请求绑核、线程数不在 2～8 或与测量时不同、样本不足、测量窗内线程迁移或共用同一 CPU、预计收益不足 2% 时均分。线程数不在 2～8 时所有线程按同一规则均分，不读写测量状态。
- **核对**：`[dit-split] mode=auto pin_requested=1` 里的 `pin_requested` 只表示已请求绑核，不代表操作系统已绑核成功。线程→CPU 的实际映射只来自测量窗内每次内核入口处的采样，见收尾报告各形状的 `cpu=5,6,7`；未测量时不显示。收尾报告区分均分（附具体原因）、临时加权（第二窗测量中）和加权（定稿），边界只在加权状态下展示。

Android 默认 `off`。对比加权收益时使用 `even` 和 `auto`，两者使用同样的线程池。

### DiT 专项验收

改动 DiT 后，按[专项验收](../docs/quantization-qa.md#67-cfg-单分支-dit-专项验收)在两块板上分别回放同源参考。优化内核时还要比较加速开关前后的逐帧结果和 WAV。L4 的蒸馏 latent 对官方参考仅作诊断，不能代替同源回放。

交叉编译时加 `-DVOXCPM_BUILD_TESTS=ON`，完成对应板型的模型和库部署后执行以下专项检查。用 `dit-matmul9-test` 检查九列内核和 ggml 回退，用 `dit-row-split-test` 检查两窗校准与均分回退。

### QCS8550 专项检查

`references/cfg/k12_single_v1/dit.npz` 保存 VoxCPM1.5 学生检查点的开环参考，`latent_ref` 形状为 `[N,64,4]`。N 取同批 `manifest.json` 的 `num_frames`。同源回放须使用对应的 1.5 CFG 单分支 GGUF，并按[专项验收](../docs/quantization-qa.md#67-cfg-单分支-dit-专项验收)核对完整帧序列。

逐步归因：设置 `VOXCPM_DIT_STEP_DUMP=<path>` 时 `voxcpm-dit-replay` 另把每帧每个 Euler 步更新后的 x 写成 `[N, 10, C·T]` F32（C 连续，与第三个参数的末步输出同布局），用于与 PyTorch 逐步轨迹比较；`UnifiedCFM::set_trace_steps` 收集这些中间张量。2026-12-20 录制中 VoxCPM1.5 P 布局的索引 13 偏差据此定位到量化权重矩阵乘入口的动态 Q8_0 激活量化，首偏离在第 6 步，见 [dit-qat-distill 分析 §7.4](../dit-qat-distill/docs/training-P-lr1e-6-degradation.md)。

QCS8550 的[同源开环回放命令](../docs/quantization-qa.md#41-cfg-单分支-dit-开环对拍)从仓库根目录执行。以下测试从主机 `inference/` 目录执行。

```bash
rsync -a build-qcs8550/examples/{dit-qc-test,dit-matmul9-test,dit-row-split-test} qu:code/voxcpm1.5-qcom/inference/build-qcs8550/examples/ &&
ssh qu 'cd ~/code/voxcpm1.5-qcom/inference && export LD_LIBRARY_PATH=$PWD/build-qcs8550/ggml/src OMP_NUM_THREADS=3 &&
  taskset -c 5-7 ./build-qcs8550/examples/dit-qc-test &&
  taskset -c 5-7 ./build-qcs8550/examples/dit-row-split-test &&
  taskset -c 5-7 ./build-qcs8550/examples/dit-matmul9-test'
```

### SM6650 专项检查

先按[导出说明](../model-export/README.md#cfg-单分支-dit-开环参考)核验同源参考，再运行测试和回放。

```bash
dev=/data/local/tmp/voxcpm-mp
adb push build-android/examples/{dit-qc-test,dit-matmul9-test,dit-row-split-test,voxcpm-dit-replay} "$dev/bin/" &&
adb push ../assets/mock/references/cfg/k12_single_v1/dit.npz "$dev/mock/" &&
adb shell "cd $dev && export LD_LIBRARY_PATH=lib OMP_NUM_THREADS=3 &&
  taskset e0 ./bin/dit-qc-test && taskset e0 ./bin/dit-row-split-test && taskset e0 ./bin/dit-matmul9-test &&
  VOXCPM_PREFILL_QC=off VOXCPM_LM_QC=off VOXCPM_DIT_QC=cpu_q4 VOXCPM_DIT_QC_SCOPE=mlp \
  taskset e0 ./bin/voxcpm-dit-replay model/voxcpm1.5-0.5b-cfg-qat-P-full-fsq_mat19_gptq149_a12.gguf mock/dit.npz \
  > out/dit-sm6650.csv" &&
adb pull "$dev/out/dit-sm6650.csv" ../assets/out/
```

交叉编译时加 `-DVOXCPM_BUILD_TESTS=ON` 可一并推送 P0 与 VAE 内核测试。它们在无 I8MM 的主机上只验证布局与回退，SDOT 与 ggml 的逐位一致只能在板上确认。`vae-stream-kernel-test` 须对聚合 1、2、3、5 个 patch 均报 PASS，开启 Lane 时日志出现 `lane=1`。

```bash
adb push build-android/examples/{prefill-matmul-test,vae-repack-test,vae-stream-kernel-test} "$dev/bin/" &&
adb shell "cd $dev && export LD_LIBRARY_PATH=lib OMP_NUM_THREADS=3 VOXCPM_PREFILL_QC=off VOXCPM_LM_QC=off VOXCPM_DIT_QC=cpu_q4 VOXCPM_DIT_QC_SCOPE=mlp &&
  taskset e0 ./bin/prefill-matmul-test full && taskset e0 ./bin/vae-repack-test full &&
  taskset e0 ./bin/vae-stream-kernel-test model/voxcpm1.5-0.5b-cfg-k12_single_v1-dit_fsq_lm10.gguf &&
  VOXCPM_VAE_Q8_LANE=on taskset e0 ./bin/vae-stream-kernel-test model/voxcpm1.5-0.5b-cfg-k12_single_v1-dit_fsq_lm10.gguf"
```

九列内核：SM6650 的 CPU5～7 支持 dotprod、I8MM 和 FMLAL，`dit-matmul9-test` 报告 `FMLAL=1 I8MM=1`。`dit_fsq_lm10` 为全 F16 DiT（`F16=56 Q8_0=0`），显式设置 `VOXCPM_DIT_MATMUL9=f16` 后按 [§6.7](../docs/quantization-qa.md#67-蒸馏-dit-专项验收)验收：2026-12-22 开环回放 `off` 与 `f16` 的 CSV 逐字节一致，L4 的 mu cos 均为 0.999301，DiT 由 1625 降至 253 ms/帧。Android 默认仍为 `off`，行分配默认 `off`。
