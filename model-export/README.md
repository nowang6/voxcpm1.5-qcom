# model-export —— VoxCPM1.5 统一模型导出

> 代码已按 VoxCPM1.5 迁移（2026-12-20）：六腿对拍 `1e-6` 通过，`assets/mock/` 已重录（T=141，128 帧）。改动清单见[迁移说明](../docs/migration-voxcpm1.5.md#31-model-export)。

## 目录结构

```text
├── vae/                  # AudioVAE（CausalEncoder/CausalDecoder；只有 decoder 进入导出）
├── dit/                  # UnifiedCFM 单步估计器 VoxCPMLocDiT（不含 ODE 循环/CFG 胶水）
├── lm/                   # BaseLMStep / ResidualLMStep / PromptPrefill / FSQ / KV cache
├── feat/                 # FeatureEncoderStep（VoxCPMLocEnc + enc_to_lm_proj）
├── tools/
│   ├── export_weights.py # 官方 checkpoint → assets/weights/unified.safetensors（617 张量 fp32）
│   ├── export_gguf.py    # 统一 GGUF 导出（unified.safetensors → 单 GGUF，读回逐字节自检）
│   ├── export_tokenizer_gguf.py # tokenizer.json → models/voxcpm-tokenizer.gguf（零张量纯元数据，--verify 分词 parity 自证）
│   ├── verify.py         # 本仓实现 vs 原仓六腿对拍（同权重同输入 fp32，bit 级，阈值 1e-6）
│   ├── record_mock.py    # 原仓真实推理录制 → assets/mock/（QA 主验收轨的真实输入）
│   ├── replay_mock.py    # mock 录制回放（VAE/DiT 链路健全性检查）
│   ├── extract_prompt_feat.py # 参考音频 → prompt_feat [T_a,4,64] npz（端侧 --prompt-feat）
│   └── common.py         # 共享路径常量与原仓模块按文件路径加载器（绕过 voxcpm 重依赖链）
└── tests/                # 结构回归：各模块形状/确定性 + 统一权重加载 + 因果性
```

## 导出范围（官方版 579 个 GGUF 张量）

原仓为 `~/code/voxcpm1.5-0.5b`（可用 `VOXCPM_REPO` 修改），权重在 `/data/models/VoxCPM1.5`：主权重 `model.safetensors`，AudioVAE 为 `audiovae.pth`。FP32 统一权重共 617 个张量，GGUF 579 个，均导出 FP16。
[离线量化](../quantization/README.md)生成混合精度文件，[影子权重](../docs/shadow-weights.md)由设备运行时派生，不计入导出张量数。

| 前缀 | 张量数 | 来源（官方 checkpoint） | 说明 |
|---|---|---|---|
| `audio_vae.decoder.*` | 112 | `audiovae.pth` 的 `decoder.*` | weight_norm 旧式 hook 的 `weight_g/weight_v` 经 `compute_weight` 合并为 `weight`（38 对）；Snake `alpha` 形状 `[1,C,1]→[C,1]`；**encoder 不导出** |
| `dit.*` | 87 | `model.safetensors` 的 `feat_decoder.estimator.*` | 8 层 UnifiedCFM 单步网络（不含 ODE 循环/CFG 胶水）；LongRoPE cos/sin 为非持久 buffer 不导出，端侧按元数据重算 |
| `base_lm.*` `fsq_layer.*` `stop_proj.*` `stop_head.*` | 225 | `model.safetensors` 同名前缀 | 24 层 MiniCPM（hidden 1024、16 q 头 / 2 KV 头、LongRoPE short_factor）+ FSQ（`round(tanh(x)·9)/9`）+ stop 头，含 `embed_tokens [73448,1024]` |
| `residual_lm.*` `lm_to_dit_proj.*` `res_to_dit_proj.*` | 77 | 同上 | 8 层 Residual LM（无 embed_tokens）+ mu 拼接投影（带 bias） |
| `feat_encoder.*` `enc_to_lm_proj.*` | 78 | 同上 | 8 层 Feature Encoder（含 4D `special_token [1,1,1,1024]`，GGML 支持 4D 张量） |

四组配置（`AudioVAEConfig` / `DitConfig` / `LmConfig` / `EncConfig`）展平写入 GGUF KV
元数据（`voxcpm_*_config_*`，含 rope factor、hop_length、head_dim 等派生量），导出后
读回逐字节自检（防静默丢张量/数据损坏）。

VoxCPM1.5 CFG 蒸馏版把 `dit.*` 换成学生权重并增加 4 个 `dit.cfg_mlp.*`：FP32 621 个、GGUF 583 个张量，元数据 `voxcpm_dit_config_use_distill=1`。学生权重默认取 `/data/models/voxcpm1.5-0.5b-distill/k12_single_v1/final/model.safetensors`（`tools/common.py:DISTILL_DIT_SAFETENSORS`）。默认检查点在导出和对拍前校验 SHA256，失配即停止。显式指定其他实验路径仍做结构校验。VoxCPM-0.5B 的导出范围为官方 468 个、蒸馏 472 个 GGUF 张量，仅作历史对照。

## 用法

```bash
source .venv/bin/activate   # 首次先 uv sync（torch、transformers 版本与原仓 uv.lock 一致）

# 1. 官方 checkpoint → 统一权重 assets/weights/unified.safetensors（617 张量 fp32，
#    encoder 权重混入绊线 + 总数绊线）
python -m tools.export_weights

# 2. 原仓真实推理录制 → assets/mock/（prefill.npz / lm_init.npz / lm_steps.npz /
#    reference.wav / manifest.json / captures/；QA 主验收轨的真实输入，步骤 4 的
#    --verify 和 tools.verify 依赖 prefill.npz）。更换模型后必须重录。
#    直接用本仓 .venv 执行，工作目录为本目录；脚本内部把原仓 VoxCPM 源码插到
#    sys.path 首位，import voxcpm 始终取原仓实现
python -m tools.record_mock

# 3. 可选的官方版导出（579 张量，仅用于单独实验，部署目标见 3′）
#    fp16 转换检查有限性，写后读回逐字节校验，生成 *_info.json）
# python -m tools.export_gguf

# 3'. CFG 蒸馏版：学生 DiT（91 张量）替换 dit.* → assets/weights-distill/unified.safetensors
#     （621 张量）→ 教师对拍 → models/voxcpm1.5-0.5b-distill-unified-fp16.gguf（583 张量）
python -m tools.export_weights --dit-weights
python -m tools.verify_distill
python -m tools.export_gguf --weights-dir ../assets/weights-distill

# 4. tokenizer 词表 → models/voxcpm-tokenizer.gguf（零张量纯元数据 GGUF；
#    --verify 与 assets/mock/prefill.npz 录制的 text_token 逐位对拍）
python -m tools.export_tokenizer_gguf --verify

# 5. 结构回归
pytest tests/
```

## 对拍验证（导出正确性）

- `python -m tools.verify`：本仓各子模块实现 vs 原仓，同权重（官方 checkpoint 原始加载，
bf16→fp32 无损）、同输入（固定 seed mock）、CPU fp32 复算，六腿（VAE decoder / DiT /
Base LM 单步 / Residual LM 单步 / Feature Encoder / Prompt Prefill）按 `1e-6` 阈值验收。两侧的 torch 版本须一致。量化 L1 在同一份 Python 实现上比较权重精度。设备上的 C++ 实现、影子配置和计算内核另按[设备验收流程](../docs/quantization-qa.md#3-设备复验与测速)验证。
- `python -m tools.record_mock`：字面执行原仓推理并录制 `assets/mock/`
（`prefill.npz` 为量化主验收轨的真实输入，`lm_steps.npz` 提供 AR 开环输入，步数以录制文件为准）。
  原仓不降噪、不做文本规整，录制链路须与之一致。
- `python -m tools.replay_mock`：用录制的真实 mu/cond/x0 驱动本仓 DiT+VAE 回放，
与 `reference.wav` 对比（链路健全性）。

量化产物的质量保障（L0 块级 / L1 主验收轨 / 单步辅验）在 `../quantization/`，
口径见 [`../docs/quantization-qa.md`](../docs/quantization-qa.md)。

## 参考音色特征

端侧没有 AudioVAE 编码器。`tools/extract_prompt_feat.py` 在主机上把参考音频按原仓方式重采样到 44.1 kHz、左填充到 patch 长度 7056 的整数倍，用 `audiovae.pth` 的编码器提取 `[T_a,4,64]` 特征。命令见[推理说明](../inference/README.md#生成参考音色特征)。VoxCPM-0.5B 的 NPZ 为 16 kHz、`[T_a,2,64]`，不可沿用。

## 蒸馏 DiT 开环参考

在 `model-export/` 用当前蒸馏检查点和同源的 `assets/weights-distill/unified.safetensors` 生成或复核参考文件。常规复验用第二条 Python 命令，生成命令会替换已有参考文件。

```bash
source .venv/bin/activate
python -m tools.record_distill_dit --gguf ../models/voxcpm1.5-0.5b-distill-unified-fp16.gguf
python -m tools.record_distill_dit --check --gguf ../models/voxcpm1.5-0.5b-distill-unified-{fp16,q4_0}.gguf
```

[dit_distill.npz](../assets/mock/dit_distill.npz) 按原始帧索引保存 FP32 的 `mu [N,1024]`、`cond`、`x0`、`latent_ref`（后三者均为 `[N,64,4]`，N 为 `manifest.json` 的 `num_frames`，当前录制为 128），另存求解网格 `t_span`、`cfg_value`、`sway_sampling_coef`、`distill_use_dt` 和 `checkpoint_sha256`。原始 `captures/` 保持不变。

每帧单独输入官方录制的 mu、cond 和 x0。用训练仓蒸馏估计器和 [verify_distill 的参考求解器](tools/verify_distill.py) 计算 CPU FP32 输出，再用导出侧实现逐帧交叉验证，最大绝对误差须 ≤ 1e-6。固定 10 步、w=2、sway=1、dt 嵌入为零，使用 FP32 网格。可选的 `--gguf` 从检查点重算 F16 和相应的量化张量，检查待测模型是否同源。

此文件仅用于[蒸馏 DiT 开环对拍](../docs/quantization-qa.md#41-蒸馏-dit-开环对拍)。L4 继续使用完整原始录制和 `--x0-dir ../assets/mock/captures`。
