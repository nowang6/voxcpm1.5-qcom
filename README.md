# voxcpm1.5-qcom

本项目将 VoxCPM1.5 部署到高通 ARM64 设备上。给定待朗读的文本、参考音色特征和参考音频的转写，`tts-bin` 在设备上用 3 个 CPU 核合成语音，输出 44.1 kHz PCM16 WAV。

模型导出和量化在 Linux x86_64 主机上完成。端侧推理使用 C++ 和 ggml，目前支持 SM6650（Android）和 QCS8550（Ubuntu）。

> **迁移状态（2026-12-21）**：`cfg-distill/`、`model-export/`、`quantization/` 已按 VoxCPM1.5 迁移——蒸馏产物 `models/voxcpm1.5-0.5b-distill-unified-{fp16,q4_0}.gguf`（583 张量）已导出并量化。L0 通过，L1 有 13/15 项通过，`lm_hidden` 和 `seam_fsq` 超差。主机 L2 已能运行，按原门槛未通过。见 [量化验收快照](quantization/README.md#验收快照)。合成和 L4 已适配，默认量化版未通过 L4，评测仍待迁移。

另有两份[FP16 分组实验候选](quantization/README.md)通过 L0、L1 全部 15 项和主机 L2。默认产物保持不变。两份候选中的 `dit_fsq_lm10` 已通过主机和 [QCS8550 的 L4](docs/architecture.md#74-qcs8550-复测记录voxcpm152026-12-20)，仍待质量评测。

## 仓库结构

| 目录 | 用途 |
|---|---|
| [`model-export/`](model-export/README.md) | 导出 GGUF 模型和分词器，校验模型输出。格式与张量数见[产物契约](model-export/README.md#产物契约) |
| [`quantization/`](quantization/README.md) | 量化模型并检查精度 |
| [`inference/`](inference/README.md) | 在设备上合成语音 |
| [`cfg-distill/`](cfg-distill/README.md) | 训练 VoxCPM1.5 蒸馏 DiT，减少 DiT 计算量。代码已迁移，首个学生权重（K12 教材 TTS 数据）已训出待评测；现有 0.5B 学生权重不可复用 |
| [`dit-qat/`](dit-qat/README.md) | 蒸馏 DiT 量化感知训练：ggml 字节级伪量化、六种布局 PTQ 回放、QAT 训练与导出。已实现并冒烟验证，首轮 F/P 回放与 QAT 产物的导出/量化/主机与 QCS8550 推理链路见其 README；首轮完整训练退化，配方待定 |
| [`eval/`](eval/README.md) | 评测朗读准确性、音色相似度和音质 |
| [`formal/`](formal/README.md) | 推理运行时的 TLA+ 规格与 TLC 检查。不替代 L0～L4 数值验收 |
| `assets/` | 存放参考音频、测试数据和中间权重 |
| `models/` | 存放模型和分词器的 GGUF 文件 |
| `docs/` | [架构与设计决策](docs/architecture.md) · [影子权重](docs/shadow-weights.md) · [量化验收标准](docs/quantization-qa.md) |

## 从模型导出到端侧合成

以下示例以 VoxCPM1.5 CFG 蒸馏版为部署目标（学生权重 `/data/models/voxcpm1.5-0.5b-distill/k12_single_v1/final/model.safetensors`，见[蒸馏链路](cfg-distill/README.md)）；官方权重只用于统一权重导出、对拍与夹具录制。每一步都从仓库根目录执行。

### 1. 导出模型和分词器

默认从 `~/code/voxcpm1.5-0.5b` 读取原仓代码，可通过 `VOXCPM_REPO` 修改路径。权重放在 `/data/models/VoxCPM1.5`，主权重为 `model.safetensors`，AudioVAE 为 `audiovae.pth`。对拍、录制和参考音色提取使用原仓实现。合成使用 `tts-bin`。

以下命令复用现有 `assets/mock/`，并只读校验蒸馏开环参考。若缺少录制或更换了官方模型，请先按[录制说明](model-export/README.md#1-准备官方权重和对拍数据)生成整包。首次生成参考、更换录制或更换学生检查点时，按[蒸馏开环参考](model-export/README.md#蒸馏-dit-开环参考)重新生成对应文件。

```bash
cd model-export
source .venv/bin/activate
python -m tools.export_weights --official        # 官方 → assets/weights/（617 张量，供 verify 对拍）
python -m tools.verify                         # 六腿对拍，阈值 1e-6
python -m tools.export_weights                 # 蒸馏 DiT → assets/weights-distill/（621 张量）
python -m tools.verify_distill
python -m tools.export_gguf --weights-dir ../assets/weights-distill   # → models/voxcpm1.5-0.5b-distill-unified-fp16.gguf（583 张量）
python -m tools.record_distill_dit --check --gguf ../models/voxcpm1.5-0.5b-distill-unified-fp16.gguf
python -m tools.export_tokenizer_gguf --verify
```

### 2. 量化模型

文件名中的 `q4_0` 表示[离线量化策略](quantization/README.md)。以 Q8_0 为主的 GGUF 在设备加载后按阶段派生[影子权重](docs/shadow-weights.md)，无需额外导出或传输副本。双 LM 在 prefill 使用 Q8_0，单步解码时将 MLP 转为 Q4_0。VoxCPM1.5 蒸馏 DiT 离线为 21 个 Q8_0 SwiGLU 矩阵 + 其余 F16，端侧 `cpu_q4 + mlp` 只重排这 21 个矩阵（QCS8550 已核对 `q8_copy=21`）；含保留 F16 分组的候选默认三开关全 `off`，仅上游保留 F16 且蒸馏 DiT 为 P 布局时可单独验证 DiT 重排。

```bash
cd quantization
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_OPENMP=OFF
cmake --build build --target quantize -j"$(nproc)"
./build/quantize \
  --input ../models/voxcpm1.5-0.5b-distill-unified-fp16.gguf \
  --output ../models/voxcpm1.5-0.5b-distill-unified-q4_0.gguf \
  --threads 8
```

### 3. 验收量化精度

脚本自动匹配 FP16 基准模型，执行 L0 块级检查和 L1 精度验收。L1 以 `assets/mock/prefill.npz` 的结果为准。仅检查量化时用 `SKIP_L2=1`。L0 通过，L1 有 13/15 项通过，`lm_hidden` 和 `seam_fsq` 超差。主机 L2 已能运行，按原门槛未通过。见 [量化验收快照](quantization/README.md#验收快照)。严格模式会以非零退出，诊断模式会继续运行单步辅验。

```bash
source model-export/.venv/bin/activate
SKIP_L2=1 ./quantization/run_qa.sh                 # 默认即 models/voxcpm1.5-0.5b-distill-unified-q4_0.gguf
SKIP_L2=1 ./quantization/run_qa.sh models/voxcpm1.5-0.5b-distill-unified-q4_0.gguf --report-only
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
