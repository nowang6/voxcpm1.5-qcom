# voxcpm1.5-qcom

本项目将 VoxCPM1.5 部署到高通 ARM64 设备上。给定待朗读的文本、参考音色特征和参考音频的转写，`tts-bin` 在设备上用 3 个 CPU 核合成语音，输出 44.1 kHz PCM16 WAV。

模型导出和量化在 Linux x86_64 主机上完成。端侧推理使用 C++ 和 ggml，目前支持 SM6650（Android）和 QCS8550（Ubuntu）。

> **迁移状态（2026-12-20）**：`cfg-distill/`、`model-export/`、`quantization/` 已按 VoxCPM1.5 迁移——蒸馏产物 `models/voxcpm1.5-0.5b-distill-unified-{fp16,q4_0}.gguf`（583 张量）已导出并量化。L0 通过，L1 有 13/15 项通过，`lm_hidden` 和 `seam_fsq` 超差。主机 L2 已能运行，按原门槛未通过。见 [量化验收快照](quantization/README.md#验收快照)。合成和 L4 已适配，默认量化版未通过 L4，评测仍待迁移。

另有两份[FP16 分组实验候选](quantization/README.md)通过 L0、L1 全部 15 项和主机 L2。默认产物保持不变。两份候选中的 `dit_fsq_lm10` 已通过主机和 [QCS8550 的 L4](docs/architecture.md#74-qcs8550-复测记录voxcpm15-2026-12-20)，仍待质量评测。

## 仓库结构

| 目录 | 用途 |
|---|---|
| [`model-export/`](model-export/README.md) | 导出 GGUF 模型和分词器，校验模型输出 |
| [`quantization/`](quantization/README.md) | 量化模型并检查精度 |
| [`inference/`](inference/README.md) | 在设备上合成语音 |
| [`cfg-distill/`](cfg-distill/README.md) | 训练 VoxCPM1.5 蒸馏 DiT，减少 DiT 计算量。代码已迁移，首个学生权重（K12 教材 TTS 数据）已训出待评测；现有 0.5B 学生权重不可复用 |
| [`eval/`](eval/README.md) | 评测朗读准确性、音色相似度和音质 |
| `assets/` | 存放参考音频、测试数据和中间权重 |
| `models/` | 存放模型和分词器的 GGUF 文件 |
| `docs/` | [架构与设计决策](docs/architecture.md) · [影子权重](docs/shadow-weights.md) · [量化验收标准](docs/quantization-qa.md) |

## 从模型导出到端侧合成

以下示例以 VoxCPM1.5 CFG 蒸馏版为部署目标（学生权重 `/data/models/voxcpm1.5-0.5b-distill/k12_single_v1/final/model.safetensors`，见[蒸馏链路](cfg-distill/README.md)）；官方权重只用于统一权重导出、对拍与夹具录制。每一步都从仓库根目录执行。

### 1. 导出模型和分词器

默认从 `~/code/voxcpm1.5-0.5b` 读取原仓代码，可通过 `VOXCPM_REPO` 修改路径。权重放在 `/data/models/VoxCPM1.5`，主权重为 `model.safetensors`，AudioVAE 为 `audiovae.pth`。对拍、录制和提示特征提取都调用原仓的推理接口。

```bash
cd model-export
source .venv/bin/activate
python -m tools.export_weights                 # 官方 → assets/weights/（617 张量，供 verify 对拍）
python -m tools.record_mock                    # 首次导出或更换模型时重录 assets/mock/，旧录制只适用于 VoxCPM-0.5B
python -m tools.verify                         # 六腿对拍，阈值 1e-6
python -m tools.export_weights --dit-weights   # 蒸馏 DiT → assets/weights-distill/（621 张量）
python -m tools.verify_distill
python -m tools.export_gguf --weights-dir ../assets/weights-distill   # → models/voxcpm1.5-0.5b-distill-unified-fp16.gguf（583 张量）
python -m tools.record_distill_dit --gguf ../models/voxcpm1.5-0.5b-distill-unified-fp16.gguf
python -m tools.export_tokenizer_gguf --verify
```

### 2. 量化模型

文件名中的 `q4_0` 表示[离线量化策略](quantization/README.md)。以 Q8_0 为主的 GGUF 在设备加载后按阶段派生[影子权重](docs/shadow-weights.md)，无需额外导出或传输副本。双 LM 在 prefill 使用 Q8_0，单步解码时将 MLP 转为 Q4_0。VoxCPM1.5 蒸馏 DiT 离线为 21 个 Q8_0 SwiGLU 矩阵 + 其余 F16，端侧 `cpu_q4 + mlp` 只重排这 21 个矩阵（QCS8550 已核对 `q8_copy=21`）；含保留 F16 分组的候选须三开关全 `off`。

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
