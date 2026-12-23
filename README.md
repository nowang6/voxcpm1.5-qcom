# voxcpm1.5-qcom

本项目将 VoxCPM1.5 部署到高通 ARM64 设备上。给定待朗读的文本、参考音色特征和参考音频的转写，`tts-bin` 在设备上用 3 个 CPU 核合成语音，输出 44.1 kHz PCM16 WAV。

模型导出和量化在 Linux x86_64 主机上完成。端侧推理使用 C++ 和 ggml，目前支持 SM6650（Android）和 QCS8550（Ubuntu）。

> **基础量化策略 `q4_0` 未通过验收。** 该策略通过 L0，L1 的 `lm_hidden` 和 `seam_fsq` 超差（13/15 通过），主机 L2 和默认配置 L4 未通过。见[量化验收快照](quantization/README.md#验收快照)。

**QCS8550 默认部署 P-full + A12，使用 P1-D 推理预设。** 模型为 CFG-QAT 第二阶段 QAT 学生 DiT 和 GPTQ149-A12 上游，大小 924.35 MiB。固定克隆音色、CPU5～7 三线程、10 步、tempo 0.85 时，P1-D 的五轮 RTF 中位数为短句 **0.9874**、长句 **0.9321**。见[性能与验收](docs/performance-and-acceptance.md#p1-d-dit-九列-q8-融合2026-12-23)。

[双板流式回归](docs/performance-and-acceptance.md#双板流式推理验收)中，QCS8550 和 SM6650 各自的 P1-D 与 R0 均有 16 对 WAV 逐字节一致，分别有 2 对和 4 对达到生成上限。SM6650 验收显式开启九列 `all`，Android 默认仍为 `off`。

按[推理说明](inference/README.md#使用预设)准备含测试的 QCS8550 构建、模型、音色和完整 mock 后，从仓库根目录运行。合成和验收省略 `--profile` 时使用 `P1D`，脚本先验证 R0 和 P1-D，验收耗时另计。

```bash
bash inference/scripts/run.sh --text '你好，欢迎体验语音合成。'
bash inference/scripts/run.sh --profile R0 --text '你好，欢迎体验语音合成。'  # 同模型回退
```

## 两阶段蒸馏

| 阶段 | 教师 → 学生 | 目标 |
|---|---|---|
| [第一阶段 CFG 蒸馏](cfg-distill/README.md) | 官方双分支 → 单分支 `k12_single_v1` | 每个 Euler 步只做一次 DiT 前向 |
| [第二阶段 DiT 量化感知蒸馏](dit-qat-distill/README.md) | 冻结的 CFG 学生 → 同结构伪量化学生 | 补偿低精度计算误差 |

常规部署走 **CFG-QAT**，原版 A12 走 **CFG-PTQ**，直接量化第一阶段 CFG 学生，R0、AB 和 P1-D 共用默认模型验证内核。见[训练与验收](docs/distillation.md)及[文件命名与旧路径迁移](docs/model-variants.md)。已有旧产物的工作区先运行 `bash scripts/migrate_model_paths.sh`。

## 仓库结构

| 目录 | 用途 |
|---|---|
| [`model-export/`](model-export/README.md) | 导出 GGUF 模型和分词器，校验模型输出。格式与张量数见[产物契约](model-export/README.md#产物契约) |
| [`quantization/`](quantization/README.md) | 量化模型并检查精度 |
| [`inference/`](inference/README.md) | 在设备上合成语音 |
| [`cfg-distill/`](cfg-distill/README.md) | 第一阶段 CFG 蒸馏，训练单分支学生 DiT |
| [`dit-qat-distill/`](dit-qat-distill/README.md) | 第二阶段 DiT 量化感知蒸馏、布局回放和检查点导出 |
| [`eval/`](eval/README.md) | 评测朗读准确性、音色相似度和音质 |
| [`formal/`](formal/README.md) | 推理运行时的 TLA+ 规格与 TLC 检查。不替代 L0～L4 数值验收 |
| `assets/` | 存放参考音频、测试数据和中间权重 |
| `models/` | 存放模型和分词器的 GGUF 文件 |
| `docs/` | [架构与设计决策](docs/architecture.md) · [影子权重](docs/shadow-weights.md) · [量化验收标准](docs/quantization-qa.md) |

## 从模型导出到端侧合成

以下示例使用 QAT 学生 `dit-qat-distill/runs/P-full/final`。第一阶段 CFG 学生 `k12_single_v1/final` 作为 QAT 教师，提供开环参考。每一步从仓库根目录执行。

### 1. 导出模型和分词器

默认从 `~/code/voxcpm1.5-0.5b` 读取原仓代码，可通过 `VOXCPM_REPO` 修改路径。权重放在 `/data/models/VoxCPM1.5`，主权重为 `model.safetensors`，AudioVAE 为 `audiovae.pth`。对拍、录制和参考音色提取使用原仓实现。合成使用 `tts-bin`。

以下命令复用现有 `assets/mock/`，并只读校验 单分支 DiT 开环参考。若缺少录制或更换了官方模型，请先按[录制说明](model-export/README.md#1-准备官方权重和对拍数据)生成整包。首次生成参考、更换录制或更换学生检查点时，按[单分支 DiT 开环参考](model-export/README.md#cfg-单分支-dit-开环参考)重新生成对应文件。

```bash
cd model-export
source .venv/bin/activate
python -m tools.export_weights --official        # 官方 → assets/weights/official/（617 张量，供 verify 对拍）
python -m tools.verify                         # 六腿对拍，阈值 1e-6
python -m tools.export_weights                 # CFG 单分支 DiT → assets/weights/cfg/k12_single_v1/（621 张量）
python -m tools.verify_distill
python -m tools.export_gguf --weights-dir ../assets/weights/cfg/k12_single_v1   # → models/voxcpm1.5-0.5b-cfg-k12_single_v1-fp16.gguf（583 张量）
python -m tools.record_distill_dit --check --gguf ../models/voxcpm1.5-0.5b-cfg-k12_single_v1-fp16.gguf
ckpt=../dit-qat-distill/runs/P-full/final/model.safetensors
weights=../assets/weights/cfg-qat/P-full
python -m tools.export_weights --dit-weights "$ckpt" --output "$weights/unified.safetensors"
python -m tools.verify_distill --dit-weights "$ckpt" --weights-dir "$weights"
python -m tools.export_gguf --weights-dir "$weights" --model-name VoxCPM1.5-0.5B-Distill-QAT-P-full-fp16 --output ../models/voxcpm1.5-0.5b-cfg-qat-P-full-fp16.gguf
python -m tools.export_tokenizer_gguf --verify
```

### 2. 量化模型

若已有验收通过的 P-full + A12 和同源 FP16，可直接进入第 3 步。首次构建需要 [K12 校准录音和清单](quantization/README.md#p-full--a12-常规部署)。FSQ 和 19 个 Base LM 投影保留 F16，149 个 Q8_0 投影使用 GPTQ 编码。DiT 仅重排第 1～7 层的 21 个 Q8_0 SwiGLU 矩阵。

```bash
source model-export/.venv/bin/activate
source config/model-defaults.env
cmake -S quantization -B quantization/build -DCMAKE_BUILD_TYPE=Release -DGGML_OPENMP=OFF
cmake --build quantization/build --target quantize -j"$(nproc)"
python quantization/build_gptq149_a12_pfull.py --input "models/$QAT_FULL_FP16" --output "models/$CFG_DEPLOY"
```

### 3. 验收量化精度

从仓库根目录运行。自定义文件名须明确指定同源 FP16 基准。以下只跑量化验收，L1 以 `assets/mock/prefill.npz` 为准。随后按[主机对拍](inference/README.md#主机对拍)执行 L2、L4。

```bash
source model-export/.venv/bin/activate
source config/model-defaults.env
export VOXCPM_PREFILL_QC=off VOXCPM_LM_QC=off VOXCPM_DIT_QC=cpu_q4 VOXCPM_DIT_QC_SCOPE=mlp
SKIP_L2=1 ./quantization/run_qa.sh "models/$CFG_DEPLOY"
```

### 4. 部署并合成语音

按[推理说明](inference/README.md)准备目标设备，同步同一构建的程序与动态库、量化模型、分词器、[参考音色特征和转写](inference/README.md#生成参考音色特征)及完整的 `assets/mock/`。参考音色特征须用 VoxCPM1.5 的 AudioVAE 重新提取，每条形状为 `[T_a,4,64]`。

QCS8550 默认预设 P1-D、数值对照 R0 和性能基线 AB 共用 `$CFG_DEPLOY` 和 P-full QAT 学生自身的 FP32 开环参考。按[开环复验](docs/quantization-qa.md#67-cfg-单分支-dit-专项验收)准备 `$QAT_FULL_REF`。交错测速运行 `bash inference/scripts/bench.sh --profiles AB,P1D --rounds 5`。显式指定旧预设 `--profile deploy` 时使用 QAT 教师参考。

首次部署、换板、重建或更改影子配置后，先在目标设备用相同配置完成 [L4 对拍](inference/README.md#l2-与-l4-对拍)，核对[实际派生日志](docs/shadow-weights.md#在役配置与日志)，确认 cond0 校验通过、首帧 mu 余弦相似度不低于 0.999 且 stop 正常触发，再用 `tts-bin` 合成语音。

- **SM6650**（Android）使用 NDK r27d [交叉编译](inference/README.md#android--sm6650-交叉编译)，通过 ADB [部署到设备](inference/README.md#sm6650-部署与合成)。
- **QCS8550**（Ubuntu）使用 AArch64 交叉编译器构建，通过 SSH [在板端验证推理结果](inference/README.md#qcs8550-l4-对拍)。

## 代码检查

提交前检查统一由仓库根的 `scripts/lint.sh` 执行，`git commit` 时经 `.pre-commit-config.yaml` 自动触发（本地钩子，不联网）。它做三件事：通用静态检查（`ruff` 检查 Python、`clang-format` 检查 C++ 格式、`shellcheck` 检查 shell 脚本），空白与冲突标记检查，以及 5 条从硬约束派生的项目守卫（vendored ggml 改动拦截、两棵 ggml 的 Q4_0/Q8_0 核心逐字节一致、cmake 必带开关、QCS8550 运行配方、shell strict 模式）。

```bash
bash scripts/lint.sh            # 只查暂存区（提交钩子的行为）
bash scripts/lint.sh --all      # 全量首方文件
bash scripts/lint.sh --strict   # 缺少工具视为失败，而不是跳过
```

工具缺失时默认跳过并提示安装（`uv tool install ruff clang-format shellcheck`）。各检查项、守卫出处和有意关闭的规则见[代码检查与守卫](docs/architecture.md#9-代码检查与守卫)。lint 只覆盖静态与格式层面，不替代[验证与误差归因](docs/architecture.md#5-验证与误差归因)里的 L0～L4 数值验收。
