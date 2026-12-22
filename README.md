# voxcpm1.5-qcom

本项目将 VoxCPM1.5 部署到高通 ARM64 设备上。给定待朗读的文本、参考音色特征和参考音频的转写，`tts-bin` 在设备上用 3 个 CPU 核合成语音，输出 44.1 kHz PCM16 WAV。

模型导出和量化在 Linux x86_64 主机上完成。端侧推理使用 C++ 和 ggml，目前支持 SM6650（Android）和 QCS8550（Ubuntu）。

> **默认 CFG-PTQ 量化产物未通过验收。** `q4_0` 通过 L0，L1 的 `lm_hidden` 和 `seam_fsq` 超差（13/15 通过），主机 L2 和默认配置 L4 未通过。见[量化验收快照](quantization/README.md#验收快照)。

部署示例使用 `dit_fsq_lm10`。该候选通过 L0、L1、主机 L2，以及主机的 L4，并已通过 [QCS8550 L4](docs/architecture.md#74-qcs8550-复测记录voxcpm152026-12-20)和 [SM6650 L2/L4](docs/architecture.md#76-sm6650-复测记录voxcpm152026-12-22)。SM6650 上常规配置的 RTF 为 9.84，显式开启 DiT 九列 `f16` 内核并叠加 A4 后为 2.22，输出逐字节不变。评测特征和脚本已迁移，两端质量评分待实测。常规部署与 P-smoke 实验的分平台结果见[项目性能与验收](docs/performance-and-acceptance.md)。

## 两阶段蒸馏

| 阶段 | 教师 → 学生 | 目标 |
|---|---|---|
| [第一阶段 CFG 蒸馏](cfg-distill/README.md) | 官方双分支 → 单分支 `k12_single_v1` | 每个 Euler 步只做一次 DiT 前向 |
| [第二阶段 DiT 量化感知蒸馏](dit-qat-distill/README.md) | 冻结的 CFG 学生 → 同结构伪量化学生 | 补偿低精度计算误差 |

常规部署走 **CFG-PTQ**，直接量化第一阶段学生。**CFG-QAT** 经过两个阶段，P-smoke 只用于链路和性能验证。见[训练与验收](docs/distillation.md)及[文件命名与旧路径迁移](docs/model-variants.md)。已有旧产物的工作区先运行 `bash scripts/migrate_model_paths.sh`。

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

以下示例以 VoxCPM1.5 CFG 学生模型为部署目标（学生权重 `/data/models/voxcpm1.5-0.5b-distill/k12_single_v1/final/model.safetensors`，见[CFG 蒸馏](cfg-distill/README.md)）；官方权重只用于统一权重导出、对拍与夹具录制。每一步都从仓库根目录执行。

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
python -m tools.export_tokenizer_gguf --verify
```

### 2. 量化模型

`q4_0` 表示[离线量化策略](quantization/README.md)。下例单独生成 `dit_fsq_lm10`，保留 DiT、FSQ 和指定的 10 个 BaseLM 层为 F16。合成时显式关闭三个[影子开关](docs/shadow-weights.md)，避免重新量化。默认产物的生成命令见[量化说明](quantization/README.md)。

```bash
cd quantization
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_OPENMP=OFF
cmake --build build --target quantize -j"$(nproc)"
./build/quantize \
  --input ../models/voxcpm1.5-0.5b-cfg-k12_single_v1-fp16.gguf \
  --output ../models/voxcpm1.5-0.5b-cfg-k12_single_v1-dit_fsq_lm10.gguf \
  --type q4_0 --keep-f16 dit,fsq,base-3,base-7,base-9,base-13,base-16,base-18,base-19,base-20,base-21,base-23 \
  --threads 8
```

### 3. 验收量化精度

从仓库根目录运行。自定义文件名须明确指定同源 FP16 基准。以下只跑量化验收，L1 以 `assets/mock/prefill.npz` 为准。随后按[主机对拍](inference/README.md#主机对拍)执行 L2、L4。

```bash
source model-export/.venv/bin/activate
SKIP_L2=1 FP16_GGUF=models/voxcpm1.5-0.5b-cfg-k12_single_v1-fp16.gguf \
  ./quantization/run_qa.sh models/voxcpm1.5-0.5b-cfg-k12_single_v1-dit_fsq_lm10.gguf
```

### 4. 部署并合成语音

按[推理说明](inference/README.md)准备目标设备，同步同一构建的程序与动态库、量化模型、分词器、[参考音色特征和转写](inference/README.md#生成参考音色特征)及完整的 `assets/mock/`。参考音色特征须用 VoxCPM1.5 的 AudioVAE 重新提取，每条形状为 `[T_a,4,64]`。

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
