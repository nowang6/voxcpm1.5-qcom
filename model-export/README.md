# VoxCPM1.5 模型导出

`model-export` 将 VoxCPM1.5 权重导出为 FP16 GGUF，另行导出分词器，并为量化和推理录制对拍数据。部署目标是 **CFG 学生模型**（`k12_single_v1`）。官方版用于验证实现，也可单独导出。

2026-12-20 的官方版六项对拍均通过 `1e-6` 门槛。默认 CFG 单分支模型量化产物通过 L0，未通过 L1 和主机 L2，详见[量化验收快照](../quantization/README.md#验收快照)。

本工程只维护 VoxCPM1.5。语音合成统一使用[推理工程的 tts-bin](../inference/README.md)，原 Python 合成入口已移除。保留的 `main.py` 由录制工具调用，用于生成原仓对拍数据。

## 导出回归记录

2026-12-21 在临时目录补齐官方和 CFG 单分支 GGUF 后，174 项测试全部通过。官方六项对拍、学生单步和十步轨迹的最大绝对误差均为 0。重构前后两版 FP16 GGUF 分别逐字节一致。该结果只覆盖导出侧，量化验收见[验收快照](../quantization/README.md#验收快照)。

| 录制批次 | DiT 帧数 | 用途 |
|---|---:|---|
| 2026-12-20 实验 | 128 | 保留当时的量化、推理及 QAT 实验记录 |
| 2026-12-21 早期录制 | 143 | 用于 QAT 的 `frame13-v2` 历史分析，帧号仅适用于该批次 |
| 2026-12-21 工作区验收数据 | 142 | 显式传入种子 20260920，前缀长度 141，LM 单步 141 步。CFG 开环参考覆盖全部 142 帧，求解器最大绝对误差为 0 |

## 环境与输入

在仓库根目录进入子工程，后续命令均在同一环境执行。对拍时 torch 和 transformers 版本须与原仓一致。

```bash
cd model-export
uv sync  # 首次安装依赖
source .venv/bin/activate
```

| 输入 | 默认位置 |
|---|---|
| 原仓源码 | `~/code/voxcpm1.5-0.5b`，可用 `VOXCPM_REPO` 指定 |
| 官方权重与分词器 | `/data/models/VoxCPM1.5/` 下的 `model.safetensors`、`audiovae.pth` 和 `tokenizer.json` |
| CFG 学生 DiT | `/data/models/voxcpm1.5-0.5b-distill/k12_single_v1/final/model.safetensors` |

默认路径见 [tools/common.py](tools/common.py)。导出和对拍前会校验默认学生检查点的 SHA256，失配即停止。其他检查点见[实验检查点](#实验检查点)。

## 导出流程

### 1. 准备官方权重和对拍数据

[权重导出器](tools/export_weights.py)统一张量名称，排除 AudioVAE 编码器，检查张量总数并写入 `assets/weights/official/unified.safetensors`。

```bash
python -m tools.export_weights --official
```

已有同源的完整 `assets/mock/` 时直接复用。**以下命令会清理原有捕获文件并覆盖录制数据。** 仅在首次录制或更换官方模型时运行，若需复现实验请先保留原始整包。录制工具调用原仓推理，不降噪、不做文本规整。

```bash
python -m tools.record_mock
```

[录制工具](tools/record_mock.py) 设置全局随机种子，[main.py](main.py) 同时向 `generate_streaming` 显式传入 `seed=20260920`。旧工具只设置全局种子，原仓在 `seed=None` 时会重新抽取生成种子，清单里的相同数字无法保证生成噪声一致。更换录制后，须用新捕获文件重新生成[单分支 DiT 开环参考](#cfg-单分支-dit-开环参考)。

录制结果包括 `manifest.json`、`prefill.npz`、`lm_init.npz`、`lm_steps.npz`、`captures/` 和 `reference.wav`。量化主验收使用 `prefill.npz`，L2 和 L4 使用完整录制包。录制帧数 N 取自 [manifest.json](../assets/mock/manifest.json) 的 `num_frames`。前缀长度取 `prefill.t_prefill`，LM 单步数取 `lm_steps.npz` 中 `position` 的长度。

### 2. 验证官方实现并导出分词器

```bash
python -m tools.verify
python -m tools.export_tokenizer_gguf --verify
pytest tests/
```

- [tools.verify](tools/verify.py) 在 CPU 上用相同的 FP32 权重和固定输入对照原仓，覆盖 AudioVAE 解码器、DiT、BaseLM 单步、ResidualLM 单步、FeatEncoder 和 Prompt Prefill，误差门槛为 `1e-6`。额外的真实 prefill 回放仅用于诊断。
- [分词器导出器](tools/export_tokenizer_gguf.py)将分词 ID 与 `prefill.npz` 中的 `text_token` 逐位核对。
- [结构测试](tests/)覆盖模块形状、确定性、统一权重加载和因果性。需要单独检查 DiT 与 VAE 链路时，可用 `python -m tools.replay_mock` 回放录制输入并与 `reference.wav` 比较。

### 3. 导出模型 GGUF

**第一阶段 CFG 学生（默认）**使用学生 DiT 替换官方估计器，写入 `assets/weights/cfg/k12_single_v1/unified.safetensors`。导出 GGUF 前，先用训练仓参考实现核对估计器单步输出和 10 步轨迹，误差门槛为 `1e-6`。

```bash
python -m tools.export_weights
python -m tools.verify_distill
python -m tools.export_gguf --weights-dir ../assets/weights/cfg/k12_single_v1
```

**官方版**直接读取第 1 步生成的统一权重。仅在需要官方版 GGUF 时执行。

```bash
python -m tools.export_gguf
```

[GGUF 导出器](tools/export_gguf.py)检查 FP16 数值有限性，写盘后逐字节读回校验，并生成 `*_info.json`。后续按[量化说明](../quantization/README.md)生成混合精度文件，按[设备验收流程](../docs/quantization-qa.md#3-设备复验与测速)验证推理配置。

## 产物契约

### 官方版与 CFG 单分支模型

下表路径相对仓库根目录。量化前后 GGUF 张量总数保持不变，运行时派生的[影子权重](../docs/shadow-weights.md)单独计算。

| 版本 | FP32 张量 | GGUF 张量 | FP16 输出 |
|---|---:|---:|---|
| CFG 单分支模型 | 621 | 583 | `models/voxcpm1.5-0.5b-cfg-k12_single_v1-fp16.gguf` |
| 官方版 | 617 | 579 | `models/voxcpm1.5-0.5b-official-fp16.gguf` |

CFG 单分支模型的默认量化文件为 `models/voxcpm1.5-0.5b-cfg-k12_single_v1-q4_0.gguf`，校验时使用同源 FP16 文件。以下分布为 2026-12-20 的导出与量化记录，官方版当时仅导出 FP32 权重，GGUF 数据为推算值。

| 版本 | Q4_0 | Q8_0 | F16 | FP16 → 量化（MiB） |
|---|---:|---:|---:|---:|
| CFG 单分支模型（实测） | 16 | 313 | 254 | 1615.00 → 890.95 |
| 官方版（推算） | 16 | 313 | 250 | 约 1611 → 约 887 |

### 模型布局

各模块通过 [weights.py](weights.py) 按前缀读取统一权重并严格校验参数。双 LM、DiT 和 FeatEncoder 共享 [MiniCPM 基础算子](minicpm/layers.py)，因果注意力与非因果注意力独立实现。

本地 `AudioVAE` 仅提供解码。配置保留 `encoder_dim` 和 `encoder_rates`，用于维持 GGUF 元数据和采样步长。需要编码时使用下方的原仓音色提取工具。

`general.architecture` 为 `voxcpm-unified`。四组配置按 `voxcpm_{audio_vae|dit|lm|enc}_config_<field>` 展平写入 GGUF，包含 `hop_length`、`head_dim` 和 RoPE 参数。LongRoPE 的 cos/sin 表由运行时重建。

| 模块与 GGUF 前缀 | 张量数 | 来源与布局 |
|---|---:|---|
| [AudioVAE](vae/) · `audio_vae.decoder.*` | 112 | 仅导出 `audiovae.pth` 的 `decoder.*`。合并 38 对 weight_norm 参数 `weight_g` 和 `weight_v`，Snake `alpha` 从 `[1,C,1]` 变为 `[C,1]`。上采样倍率依次为 7、7、6、3、2 |
| [DiT](dit/) · `dit.*` | 官方 87，单分支 91 | 官方权重来自 `model.safetensors` 的 `feat_decoder.estimator.*`。8 层非因果单步网络，输入为时间条件、mu、cond 和带噪特征，ODE 循环和 CFG 由推理端处理 |
| [BaseLM](lm/) · `base_lm.*`、`fsq_layer.*`、`stop_proj.*`、`stop_head.*` | 225 | 24 层 MiniCPM，隐藏维度 1024，16 个查询头、2 个 KV 头，词嵌入为 `[73448,1024]`。FSQ 使用 `round(tanh(x) × 9) / 9` |
| [ResidualLM](lm/) · `residual_lm.*`、`lm_to_dit_proj.*`、`res_to_dit_proj.*` | 77 | 8 层，无独立词嵌入。两个带偏置的投影将两路隐藏状态映射到 DiT 条件 mu |
| [FeatEncoder](feat/) · `feat_encoder.*`、`enc_to_lm_proj.*` | 78 | 8 层非因果编码器，保留 `special_token [1,1,1,1024]`，取 CLS 位置输出 |

双 LM 和 FeatEncoder 使用 `model.safetensors` 中的同名前缀。CFG 单分支模型仅替换 `dit.*`，其中新增 4 个 `dit.cfg_mlp.*` 张量。[DiT 加载器](../inference/src/unified-cfm.cpp)要求 CFG 单分支模型的 `voxcpm_dit_config_use_distill` 为真且 4 个张量齐全，官方版为假且这 4 个张量全部缺省。

### 分词器与音色

- `models/voxcpm-tokenizer.gguf` 从同源的 `tokenizer.json` 导出，只含 `tokenizer.ggml.*` 元数据，张量数为 0。
- 端侧没有 AudioVAE 编码器。主机上的 [extract_prompt_feat.py](tools/extract_prompt_feat.py) 用 soxr 将参考音频重采样到 44.1 kHz，不降噪，左填充到 7056 个采样点的整数倍，再用 `audiovae.pth` 的编码器[提取参考特征](../inference/README.md#生成参考音色特征)。
- 部署时同步 `zero_shot_prompt_feat.npz` 和 `zero_shot_prompt.txt`。`prompt_feat` 形状为 `[T_a,4,64]`，每个 patch 含 4 个 latent 帧，流式解码预热至少需要两个 patch。批量提取工具在写出前校验形状、长度和有限性，运行 `python -m tools.extract_prompt_feat --self-check` 可与录制数据对拍。

## CFG 单分支 DiT 开环参考

使用同一学生检查点、`assets/weights/cfg/k12_single_v1/unified.safetensors` 和原始 `captures/`。已有参考时，量化后用 `--check` 复核参考及两个 GGUF 的 DiT 权重。

```bash
python -m tools.record_distill_dit --check --gguf ../models/voxcpm1.5-0.5b-cfg-k12_single_v1-{fp16,q4_0}.gguf
```

首次生成或更新参考时执行以下命令。**该命令会替换已有的 [dit.npz](../assets/mock/references/cfg/k12_single_v1/dit.npz)**，原始 `captures/` 保持不变。

```bash
python -m tools.record_distill_dit --gguf ../models/voxcpm1.5-0.5b-cfg-k12_single_v1-fp16.gguf
```

[录制工具](tools/record_distill_dit.py)逐帧读取官方录制的 mu、cond 和 x0，用训练仓单分支估计器和[参考求解器](tools/verify_distill.py)计算 CPU FP32 输出，再与导出侧实现交叉验证。固定 10 步、`w=2`、`sway=1`、dt 嵌入为零，使用 FP32 网格，最大绝对误差须 ≤ `1e-6`。

- **参考数据**按原始帧索引保存 FP32 的 `mu [N,1024]` 和形状均为 `[N,64,4]` 的 `cond`、`x0`、`latent_ref`。N 取自 `manifest.json` 的 `num_frames`。另存 `t_span`、`cfg_value`、`sway_sampling_coef`、`distill_use_dt` 和实际检查点的 `checkpoint_sha256`。
- **布局与来源**通过可选参数 `--gguf` 校验。工具按 [dit-qat-distill](../dit-qat-distill/README.md) 的布局规则识别 `dit.*` 二维张量的类型（F/P/M/A/B/C），要求一维张量全为 F16，类型分布和逐张量类型均匹配，再从检查点重算相应精度的权重，逐字节比对。可用 `--layout F` 指定 FP16 布局，或用 `--layout P` 指定默认量化布局。

该参考仅用于[CFG 单分支 DiT 开环对拍](../docs/quantization-qa.md#41-cfg-单分支-dit-开环对拍)。L4 继续使用完整原始录制和 `--x0-dir ../assets/mock/captures`。

### 实验检查点

第二阶段 CFG-QAT 与第一阶段 CFG 的单分支结构相同。推理字段只区分双分支和单分支，训练来源按[模型变体](../docs/model-variants.md)记录。

[dit-qat-distill](../dit-qat-distill/README.md) 的学生检查点为含 91 个裸名键的 FP32 safetensors。显式指定其他检查点时执行结构校验，跳过默认检查点的 SHA256 比对。为每个实验使用独立目录和文件名，避免覆盖默认权重、GGUF 和开环参考。

官方和 CFG 学生的实验权重都须用 `--output` 指定独立路径。导出器按来源设置 GGUF 的 `general.name`，移动或改名不改变该字段。官方默认值为 `VoxCPM1.5-0.5B-Unified-fp16`，CFG 学生为 `VoxCPM1.5-0.5B-Distill-Unified-fp16`。从 `cfg-qat/<实验名>/` 导出时使用 `VoxCPM1.5-0.5B-Distill-QAT-<实验名>-fp16`。复现归档时可用 `--model-name` 显式指定原值，例如 P-smoke 为 `VoxCPM1.5-0.5B-Distill-QAT-P-smoke-fp16`。量化会复制此字段，改值会改变文件哈希。

以下示例使用已验证导出链路的短程实验 `P-W`，按实际运行目录修改 `EXP`。

```bash
EXP=P-W
CKPT="../dit-qat-distill/runs/$EXP/best/model.safetensors"
A="../assets/weights/cfg-qat/$EXP"
REF="../assets/mock/references/cfg-qat/$EXP/dit.npz"
MODEL="../models/voxcpm1.5-0.5b-cfg-qat-$EXP"
mkdir -p "$A"
python -m tools.export_weights --dit-weights "$CKPT" --output "$A/unified.safetensors"
python -m tools.verify_distill --dit-weights "$CKPT" --weights-dir "$A"
python -m tools.export_gguf --weights-dir "$A" --model-name "VoxCPM1.5-0.5B-Distill-QAT-$EXP-fp16" \
    --output "$MODEL-fp16.gguf"
python -m tools.record_distill_dit --dit-weights "$CKPT" --weights-dir "$A" --out "$REF" \
    --gguf "$MODEL-fp16.gguf" --layout F
```

按默认布局量化并保存为 `$MODEL-q4_0.gguf` 后，在同一终端复核。

```bash
python -m tools.record_distill_dit --dit-weights "$CKPT" --weights-dir "$A" --out "$REF" \
    --check --gguf "$MODEL-q4_0.gguf" --layout P
```

推理脚本优先读取本地同源 GGUF。实验权重和参考不入库，关键数值记入对应实验文档。
