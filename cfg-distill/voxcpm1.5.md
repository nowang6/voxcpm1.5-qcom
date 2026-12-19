# voxcpm1.5

本文描述 cfg-distill 内置的 `voxcpm` 包：**VoxCPM1.5-0.5B** 的推理、全参数微调与 CFG 蒸馏代码，配合 `/data/models/VoxCPM1.5` 教师。蒸馏流程见 [README](README.md)，与 VoxCPM-0.5B 的差异见[迁移说明](../docs/migration-voxcpm1.5.md)。

代码抽取自 OpenBMB/VoxCPM，并以原仓 `~/code/voxcpm1.5-0.5b`（`300e4260` 的推理精简版）为对齐基准：`modules/minicpm4/`、`modules/locenc/`、`modules/layers/` 与原仓逐字节相同，`modules/locdit/` 与原仓只差蒸馏补丁。

与上游相比的简化与拆分：

- 只支持 voxcpm 架构的 VoxCPM1.5-0.5B 配置（patch 4、DiT / FeatEncoder / ResidualLM 各 8 层、`max_length` 8192、44.1 kHz AudioVAE），不含 voxcpm2 相关代码（`voxcpm2.py`、`audio_vae_v2.py`、`local_dit_v2.py`）
- 删除 LoRA 相关代码，只保留全参数微调
- 删除 denoiser（ZipEnhancer）、argbind 与 CLI，改为 argparse + YAML；提示音频用 soundfile 读取、soxr 重采样，与原仓一致，不降噪、不规整
- 原仓的单文件 `model/voxcpm.py` 拆为 `config.py`（配置）、`voxcpm.py`（结构与训练前向）、`generation.py`（生成 Mixin）、`loader.py`（加载）、`utils.py`（工具），便于分别维护
- 新增蒸馏补丁：`local_dit.py` 的 `cfg_mlp` 与 `w` 注入，`unified_cfm.py` 的 `teacher_estimator`、`compute_cfg_distill_loss`、`distill_solver`，以及 `voxcpm.py::compute_dit_conditions`（预计算）
- 新增 `training/`：原仓精简版没有训练代码，这里保留 jsonl 清单加载、打包器与 BatchProcessor，供 `train.py` 和预计算脚本使用
- 模型权重路径默认 `/data/models/VoxCPM1.5`（`model.safetensors` + `audiovae.pth` + `config.json` + 分词器）

## 环境

```bash
uv sync          # 安装依赖到 .venv（torch / transformers 版本与原仓 uv.lock 一致）
source .venv/bin/activate
```

脚本从 `cfg-distill/` 运行，需要 `PYTHONPATH=.`。

## 推理

```bash
# 无参考音频 (zero-shot)
python infer.py --text "你好，欢迎使用 VoxCPM 语音合成模型。" --output output.wav

# 声音克隆（提供 prompt 音频及其文本；音频任意采样率，内部 soxr 重采样到 44.1 kHz）
python infer.py --text "需要合成的目标文本。" \
    --prompt_wav data/ref.wav --prompt_text "参考音频对应的文本。" \
    --output cloned.wav --seed 42

# 微调后的 checkpoint 目录可直接作为 --model_path
python infer.py --model_path checkpoints/finetune_all/latest --text "..."
```

Python API:

```python
from voxcpm import VoxCPMTTS

tts = VoxCPMTTS(voxcpm_model_path="/data/models/VoxCPM1.5", optimize=False)
wav = tts.generate(text="你好世界", seed=42)   # np.ndarray, float32, 44.1 kHz
```

## 训练（全参数微调，非蒸馏）

1. 准备 jsonl 清单，每行：

```json
{"text": "对应的转写文本", "audio": "/absolute/path/to/x.wav"}
```

音频通过 `load_audio` 自动重采样到 44.1 kHz（AudioVAE 编码器采样率）。蒸馏用的预计算脚本不做重采样，要求 wav 已经是 44.1 kHz（由 `scripts/prepare_tts_data.py` 整理）。

2. 编辑 `conf/finetune_example.yaml`（数据路径、迭代数等）。

3. 启动训练：

```bash
python train.py --config conf/finetune_example.yaml

# 单条参数覆盖 YAML：
python train.py --config conf/finetune_example.yaml --num_iters 100 --learning_rate 5e-5

# 多卡（DDP）：
torchrun --nproc_per_node=2 train.py --config conf/finetune_example.yaml
```

说明：

- `audio_vae`（音频编解码器）始终冻结，其余参数默认全部参与训练；如需冻结 LM 保 WER，可设
  `freeze_prefixes: ["base_lm.", "fsq_layer.", "stop_proj.", "stop_actn.", "stop_head.", "enc_to_lm_proj.", "lm_to_dit_proj."]`
- TensorBoard：`tensorboard --logdir checkpoints/finetune_all/logs`（含 loss 曲线与试听音频）
- 训练中断后重新运行同一命令会自动从 `checkpoints/<save_path>/latest` 恢复（模型 + optimizer + scheduler + step）
- checkpoint 目录（`model.safetensors` + config/tokenizer/audiovae 文件）可直接用于 `infer.py --model_path`

## 代码结构

```
voxcpm/
├── tts.py             # VoxCPMTTS：推理 pipeline（加载权重、generate API）
├── model/
│   ├── config.py            # VoxCPMConfig 等（默认值 = VoxCPM1.5 config.json）
│   ├── voxcpm.py            # VoxCPMModel：forward（训练）、compute_dit_conditions（预计算）、from_local
│   ├── generation.py        # VoxCPMGenerationMixin：自回归推理（含蒸馏接线）
│   ├── loader.py            # 权重加载：safetensors 优先，容忍 cfg_mlp 缺失（零初始化）
│   └── utils.py             # 音频加载（soxr）、tokenizer 包装、dtype/device/seed 工具
├── modules/
│   ├── minicpm4/           # MiniCPM4 LM backbone（base_lm / residual_lm），与原仓相同
│   ├── locenc/             # 局部音频编码器，与原仓相同
│   ├── locdit/             # Local DiT + CFM（流匹配）；含蒸馏补丁
│   ├── audiovae/           # AudioVAE 44.1kHz 音频编解码器（hop 1764，5 级）
│   └── layers/             # 标量量化层（FSQ）
├── training/
│   ├── accelerator.py      # 单卡/DDP + AMP
│   ├── data.py             # jsonl 清单加载、collate、BatchProcessor
│   ├── packers.py          # text+audio -> 训练序列打包
│   └── tracker.py          # 日志/TensorBoard
└── utils/text_normalize.py # 文本规整（可选）
train.py                    # 全参数微调入口
infer.py                    # 推理入口
conf/finetune_example.yaml  # 训练配置示例
```

## 加载行为

- `config.json` 的 `audio_vae_config` 为必填；`patch_size`、各模块层数、`max_length` 均从配置读取，默认值与 VoxCPM1.5 一致。
- 主权重优先 `model.safetensors`，回退 `pytorch_model.bin`（自动解包 `state_dict`）；AudioVAE 同理（`audiovae.safetensors` / `audiovae.pth`）。
- 官方权重没有 `cfg_mlp.*` 四个键，加载器零初始化补齐后行为与原模型完全一致；其余缺失或多余键直接报错，避免静默漏载。
- `voxcpm/` 被 ruff 排除（vendored，保持与上游同构），修改时自行保证与原仓的数值一致性。
