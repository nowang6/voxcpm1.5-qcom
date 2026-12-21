# VoxCPM1.5-0.5B CFG 蒸馏

> 2026-12-19 起本目录面向 **VoxCPM1.5-0.5B**：教师 `/data/models/VoxCPM1.5`（8 层 DiT、patch 4、44.1 kHz AudioVAE）。代码迁移完成并通过冒烟，**训练数据为 K12 教材 TTS 音频（`k12_tts_out`，单一音色，161.7 小时）**，首个学生权重 `k12_single_v1` 已训出（验证 loss 0.0226），待 ASR 评测。VoxCPM-0.5B 的 140k 在役学生权重、v2 LMDB 和评测记录见[历史附录](#历史附录voxcpm-05b-v2)，不能复用。

蒸馏把 LocDiT 每个 Euler 步的有条件、无条件两路计算合成一路。VoxCPM1.5 每步序列为 9 列（1 个条件向量、4 个前缀位置、4 个带噪位置），官方版每步算 2 × 9 行，蒸馏后只算 9 行；生成一个音频 patch 仍用 10 步。历史 GPU 脚本的无克隆计时已移除。端侧合成与 RTF 使用 `tts-bin` 和克隆提示，固定 10 步、0.85 倍速，按[架构 §7.2](../docs/architecture.md#72-arm64-三核-cpu-基准)复测。

| 目标 | 从哪里开始 |
|---|---|
| 了解当前进度与基准 | [当前状态](#当前状态) |
| 配置环境、跑通流程 | [配置环境](#配置环境)后按[复现流程](#复现流程)执行 |
| 用 K12 教材 TTS 数据训练 | [K12 TTS 数据](#k12-tts-数据)→[预计算](#2-预计算-dit-条件)→[训练](#3-训练学生模型) |
| 已有 LMDB，准备训练或续训 | 直接[训练学生模型](#3-训练学生模型) |
| 从五库原始语料开始（全量或子集） | [整理语料](#1-整理语料五库原始语料)→[预计算](#2-预计算-dit-条件)→[训练](#3-训练学生模型) |
| 检查训练是否正常 | [首步 loss 基准](#首步-loss-基准)与[排查训练异常](#排查训练异常) |
| 了解 `cfg_mlp` 的实际行为 | [cfg_mlp 的实际行为](#cfg_mlp-的实际行为) |

## 当前状态

| 项目 | 状态 |
|---|---|
| vendored 代码 | 已迁移：配置默认值改为 1.5，蒸馏补丁与 DiT 代码原样保留（与原仓只差补丁），见 [voxcpm1.5.md](voxcpm1.5.md) |
| 依赖 | torch 2.15.0+cu132、transformers 5.27.1，与原仓 `uv.lock` 一致；torchaudio 换为 soxr |
| 冒烟（RTX 5060 Ti 16 GB） | 教师加载 `patch_size=4`、44100 Hz、DiT 8 层 91 张量；`load_dit_weights` `matched=87 missing=4 unexpected=0`；零初始化学生与教师条件分支输出差值为 0；预计算 `shapes` 为 `(64,4)`/`(1,4)`；20 步训练全部有限 |
| 训练数据 | K12 教材 TTS `k12_tts_out`：94,042 条、161.7 小时、单一音色，清单 `/data/datasets/cfg-distill/voxcpm1.5/k12-manifest/`，LMDB `lmdb-v2-k12/` |
| K12 训练 | `k12_single_v1` 已完成：28,620 步（2 epoch），首步 loss 0.093，最终训练/验证 loss 0.0226，见[首步 loss 基准](#首步-loss-基准)与[K12 v1 训练记录](#k12-v1-训练记录) |
| 待办 | ASR/CER 评测（评测子工程需先 `uv sync` 并下载 ASR 模型）；通过精度验收后测端侧收益 |
| 五库语料 | 备选配方。1/20 子集已整理 61/133 个 shard（`processed-subset20-44k/`，可续跑），尚未预计算；带宽风险见[语料明细](#语料明细) |
| 下游接入 | 已导出 583 张量的蒸馏 GGUF，L0 通过，L1 和主机 L2 未通过。见[量化验收快照](../quantization/README.md#验收快照) |

## 配置环境

以下命令从 `cfg-distill/` 执行，脚本需要 `PYTHONPATH=.`。预计算和训练需要 CUDA，默认 BF16。所有数据和产物放 `/data`（根盘空间不足）：

```
/data/models/VoxCPM1.5/                              # 教师
/data/datasets/cfg-distill/voxcpm1.5/
  k12_tts_out/                                      # K12 音频和输入 JSON
  processed-<name>-44k/{audio/,manifests/,stats.json} # 整理后的 44.1 kHz wav 与清单
  lmdb-v2-<name>/{part_00/,__meta__.json}            # 预计算 LMDB
  logs/
/data/models/voxcpm1.5-0.5b-distill/<run>/            # 学生权重与训练日志
```

```bash
uv sync  # 首次安装，Python >= 3.12；会按 pyproject 重解析 uv.lock
source .venv/bin/activate
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

## 复现流程

### K12 TTS 数据

当前训练数据是 K12 教材 TTS 音频 `/data/datasets/cfg-distill/voxcpm1.5/k12_tts_out/`（97,777 个 wav，49 GB，已是 44.1 kHz mono PCM16，单一音色合成），文本来自同目录 `k12_tts_input.json` 的 `final` 字段（文本规整后实际送入 TTS 的文本，`id` 与文件名序号一致）。清单直接引用共享目录。以下命令用于首次生成，已有 v1 快照时直接使用现有清单。

```bash
PYTHONPATH=. python scripts/build_k12_manifest.py \
    --wav_dir /data/datasets/cfg-distill/voxcpm1.5/k12_tts_out \
    --out_dir /data/datasets/cfg-distill/voxcpm1.5/k12-manifest
```

脚本读取 wav 头取时长，过滤 1–30 秒之外的样本，全部记为同一 speaker 并在全体内随机配 3–10 秒的 `ref_audio`，随机抽 500 条作验证集，另按行号从 `K12textbook/out/k12_tts_chunks_clean.jsonl` 补 `book_id` 和学段。2026-12-19 的结果：保留 94,042 条（3,735 条短于 1 秒被过滤），161.7 小时，train 93,542 / val 500，`ref_audio` 配对率 100%。`k12_tts_input.json` 共 246,156 条，增加音频或修改参数后必须用新的 `--out_dir` 和新 LMDB 从头预计算。脚本拒绝覆盖非空目录，在 `__meta__.json` 记录随机种子、各清单行数及 SHA256。新快照会重新抽取验证集，不能沿用 v1 的验证结论。

清单在 `<out_dir>/manifests/{train,val,k12tts}.jsonl`，直接交给[预计算](#2-预计算-dit-条件)。

### 1. 整理语料（五库原始语料）

```bash
# 全量：五个数据集 → 44.1 kHz mono PCM16 wav + 清单（约 580 GB，可中断重跑）
PYTHONPATH=. python scripts/prepare_tts_data.py \
    --out_dir /data/datasets/cfg-distill/voxcpm1.5/processed-full-44k --num_workers 8

# 子集：按已有清单（如 1/20 demo 的 train/val.jsonl）只整理其中的 uttid 及其 ref_audio
PYTHONPATH=. python scripts/prepare_tts_data.py \
    --out_dir /data/datasets/cfg-distill/voxcpm1.5/processed-subset20-44k --num_workers 8 \
    --subset_manifest <demo>/manifests/train.jsonl <demo>/manifests/val.jsonl
```

`--raw_dir` 默认 `/data/datasets`，五个数据集的 shard 布局见脚本内 `DATASET_SHARDS`。脚本把音频统一为 **44.1 kHz**（VoxCPM1.5 AudioVAE 的采样率）单声道 PCM16，保留时长 1–30 秒且文本非空的样本。每行清单包含 `audio`、`text`、`duration` 和 `ref_audio`，参考音频从同一说话人的 3–10 秒录音中随机选取，排除本条 uttid。仅有一个候选时可供组内其他样本使用，无可用候选时留空。历史配对率仅对应当时语料。子集源清单的文件主名必须互异。输出目录写入 `manifests/_mode.json`（模式、源清单、采样率、每 shard 上限和数据集并集），除数据集并集外，其他字段与已有记录不一致时拒绝运行，避免子集与全集的 `_partial` 互相污染。

```
<out_dir>/
  audio/<dataset>/<speaker>/<uttid>.wav              # 44.1kHz mono wav
  manifests/{aishell3,librilts,vctk,wenetspeech4tts,emilia}.jsonl
  manifests/train.jsonl   # 合并 + shuffle（已剔除 val）；子集模式下按源清单逐行重写
  manifests/val.jsonl     # 官方 valid（emilia）+ 每集随机 100 条；子集模式同上
  manifests/_mode.json    # 本次运行的模式护栏
  stats.json              # 条数/时长/过滤计数
```

中断后重跑同一命令即可。已有 WAV 须为 44.1 kHz 单声道 PCM16。无 `_mode.json` 的旧输出目录须换新目录。脚本从 `manifests/_partial/<dataset>__<shard>.jsonl` 恢复已完成的分片。子集模式在读取 tar 成员字节前就跳过范围外的 uttid：WenetSpeech 每个 shard 约 11 GB 的 wav 全部排在 txt 之前，不跳过会把它们全部落临时文件。冒烟用 `--max_per_dataset N` 时注意它按 **每个 shard** 计数，且必须换 `--out_dir`。旧版子集强制不限量，可直接续跑。旧版 `full` 记录缺少上限，无法区分全量与冒烟，须换目录。

机械盘上 tar.gz 的流式读取必须带大缓冲：`tarfile` 默认经 8 KB 的 `BufferedReader` 读压缩流，配 128 KB 的内核 readahead 只有约 18 MB/s；脚本用 16 MB 缓冲打开（`TAR_STREAM_BUF`），实测约 200 MB/s。`--num_workers` 不宜过大，4 路并发时聚合约 115 MB/s；非子集模式也可以分批传 `--datasets`（`_mode.json` 取并集），已完成的分片从 `_partial` 续跑，但最后一次运行须包含全部数据集，`train/val.jsonl` 只覆盖当次传入的数据集。子集模式须一次覆盖所有目标和参考音频所属的数据集，脚本会在写盘前检查 `--datasets`，并在全部 WAV 校验通过后替换清单。

### 2. 预计算 DiT 条件

冻结 FeatEncoder、BaseLM、FSQ、ResidualLM 和投影层，将输出按 patch 缓存。训练时直接读取缓存，省去每轮重复运行 LM 的开销。

```bash
# 已有 v1 缓存可跳过。重算 K12 时用新目录，训练时同步替换下节的两个 LMDB 路径。
# 366 万 patch、11 GB，RTX 5060 Ti 约 3 小时
PYTHONPATH=. python scripts/precompute_dit_conditions.py \
    --pretrained_path /data/models/VoxCPM1.5 \
    --manifest /data/datasets/cfg-distill/voxcpm1.5/k12-manifest/manifests/train.jsonl \
    --out_dir /data/datasets/cfg-distill/voxcpm1.5/lmdb-v2-k12-repro --batch_size 32 --num_workers 8

# 五库全量
PYTHONPATH=. python scripts/precompute_dit_conditions.py \
    --pretrained_path /data/models/VoxCPM1.5 \
    --manifest /data/datasets/cfg-distill/voxcpm1.5/processed-full-44k/manifests/train.jsonl \
    --out_dir /data/datasets/cfg-distill/voxcpm1.5/lmdb-v2-full --batch_size 8 --num_workers 8
```

吞吐由 AudioVAE 的 fp32 编码主导（目标段和参考段各编码一次），RTX 5060 Ti 上约 8.6 样本/秒，与 batch 大小无关（32 与 64 实测一致），GPU 利用率接近 100%。

有 `ref_audio` 的样本按 `[103, ref, 104, text, 101, target, 102]` 打包。参考段参与条件计算，预计算脚本在写盘前过滤掉 loss mask 全为零的 patch。输入 wav 必须已是 44.1 kHz：脚本不重采样，采样率不符会直接报错（AudioVAE 内部的断言形同虚设，不会拦住 16 kHz 输入）。

| 张量 | 单个 patch 形状 | 内容 |
|---|---|---|
| `mu` | `(1024,)` | BaseLM 和 ResidualLM 隐状态分别投影后相加 |
| `x1` | `(64, 4)` | 目标音频特征 |
| `cond` | `(64, 4)` | 前一个 patch 的音频特征 |
| `mask` | `(1, 4)` | loss 权重 |

形状从教师配置推导并写入 `__meta__.json`（连同 `patch_size`、`sample_rate`、`pretrained_path`），训练先对照教师配置核验路径、采样率、patch、全部张量形状与缓存精度。每个 patch 3080 字节，每秒音频 6.25 个 patch，每小时约 69 MB：1/20 子集约 6 GB，全量约 126 GB。

**预计算中断后可能重复部分 patch。** 脚本按已写块数恢复，用时长估算应跳过的行数（每行按 `ceil((时长秒数 + 0.0005) × 25 ÷ patch_size)` 计，不含 ref 段）。按毫秒四舍五入的清单取舍入区间上界，避免低估漏行。续跑须保持清单、音频和分块参数不变。脚本核对清单 SHA256、样本上限、计算精度、分块大小和教师路径。旧缓存缺摘要时须用新目录预计算，已完成且元数据通过训练校验的 v1 LMDB 仍可直接训练。需要精确复现时，从空输出目录一次跑完。多卡分片和末块计数见 [LMDB 存储与合并](#lmdb-存储与合并)。

### 3. 训练学生模型

教师始终是官方 DiT 的冻结副本。教师用 CFG-Zero* 的最优缩放系数 `s_star` 组合两路速度场，学生用一次前向拟合该目标。学生从官方权重起步，新增的 `cfg_mlp` 零初始化，初始输出与教师条件分支一致。学生的层数、patch 和特征维全部取自 `--pretrained_path/config.json`。

```bash
N=$(python -c "import json;print(json.load(open('/data/datasets/cfg-distill/voxcpm1.5/lmdb-v2-k12/__meta__.json'))['total_patches'])")
PYTHONPATH=. python scripts/train_voxcpm_distill.py \
    --pretrained_path /data/models/VoxCPM1.5 \
    --lmdb_dir /data/datasets/cfg-distill/voxcpm1.5/lmdb-v2-k12 \
    --w 2.0 --batch_size 256 --num_iters $(( 2 * N / 256 )) --num_workers 16 \
    --learning_rate 2.5e-5 --cfg_lr_mult 10 --warmup_steps 500 \
    --t_sampling uniform \
    --save_path /data/models/voxcpm1.5-0.5b-distill/k12_repro
```

`--num_iters` 按 LMDB 实际 patch 数取 2 epoch，开训后不得更改（调度器是单个余弦周期，改总步数会改变学习率曲线）。训练整个学生 DiT，保持 `--train_cfg_only` 关闭。时间步均匀采样以覆盖积分起点附近的大 t，`cfg_mlp` 学习率为主干的 10 倍。若用 `--init_dit` 热启动，只替换学生权重。

- **新训练先看首步 loss**，规则见[首步 loss 基准](#首步-loss-基准)。
- **续训时核对 step 和学习率**。`--save_path` 必填。已有 `final/` 时拒绝启动，未完成实验重跑同一命令会自动读取 `latest.pt`，恢复学生与优化器，并按当前总步数重放调度器。数据顺序不恢复。要独立开新实验，请换用新的 `--save_path`。
- **结束时检查日志**。确认跑满计划步数且没有 `DIVERGED`。发散时只保存到 `diverged/` 并以非零状态退出。

| 保存目录下的文件 | 默认写入时机 | 用途 |
|---|---|---|
| `latest.pt` | 每 200 步滚动更新 | 断点续训 |
| `step_0016000/model.safetensors` 等 | 每 2,000 步（`--save_interval`） | 评测和部署选型 |
| `final/model.safetensors` | 正常完成计划步数 | 核对训练状态后评测 |
| `train.log` | 每 50 步 | `loss/lr/ips` 记录 |

#### 首步 loss 基准

首步 loss 是学生（= 教师条件分支）与教师 CFG 组合场之间的 MSE，由教师和首批数据决定，与权重是否正确加载强相关。VoxCPM1.5 的基准：**K12 数据首步 loss 0.093**（验证集 20,152 个 patch 上的零初始化期望为 0.089）；五库混合语料冒烟时为 0.098。换语料时基准会在 ±10% 内浮动。

- 新训练首步 loss 须与 0.093 相差不超过 ±10%，否则停训，检查 `--pretrained_path` 是否指向 `/data/models/VoxCPM1.5`、日志是否为 `matched=87 missing=4 unexpected=0`。
- VoxCPM-0.5B v2 的"约 0.12、约 0.04 立即停训"不适用于 1.5。

#### K12 v1 训练记录

`k12_single_v1`，2026-12-19，RTX 5060 Ti 16 GB：

| 项目 | 数值 |
|---|---|
| 数据 | `lmdb-v2-k12`：93,542 条，3,663,405 个 patch，3,578 块，11 GB；预计算 3 小时 01 分（约 8.6 样本/秒） |
| 超参 | `--w 2.0 --batch_size 256 --num_iters 28620 --learning_rate 2.5e-5 --cfg_lr_mult 10 --warmup_steps 500 --t_sampling uniform` |
| 吞吐 | 约 7.1 it/s（16 worker），总耗时 67 分钟；训练期显存约 1 GB |
| loss | 首步 0.093 → 2k 步窗口均值 0.0355 → 14k 后约 0.0225，曲线平滑，无 `DIVERGED` |
| 验证 | 500 条验证集（20,152 patch，训练未见）：零初始化 0.0893 → 4k 步 0.0266 → 14k 步 0.0230 → final 0.0226；训练集同口径 0.0226，无过拟合 |
| 误差分布 | 按扩散时间分桶（final，验证集）：t∈[0,0.2) 0.005，[0.4,0.6) 0.025，[0.6,0.8) 0.046，[0.8,1] 0.022；大 t 区误差最大，与 0.5B 一致 |
| 功能抽检 | 3 条 K12 验证句 + 同音色 K12 提示（`k12_single_v1/eval_gen/`）：学生输出时长为教师的 0.96～1.15×，RMS 0.79～1.14×，峰值正常 |

14k 与 final 的验证 loss 只差 0.0004，第二个 epoch 几乎没有提升；检查点选型以 ASR 评测为准，在评测前以 `final` 为默认。评测须用 K12 教材类文本，CV3 通用集只作对照（见[语料明细](#语料明细)）。

## 接入推理与导出

训练产物只包含学生 DiT 的 estimator 权重，91 个张量，键名不带 `feat_decoder.estimator.` 前缀，包含 `cfg_mlp`。其余模块继续使用官方权重。

- **导出和量化已适配**。用 `--dit-weights`、`tools.verify_distill` 和 `tools.record_distill_dit` 处理 1.5 学生。FP32 共 621 个张量，GGUF 共 583 个。主机回放使用[同批参考](../model-export/README.md#蒸馏-dit-开环参考)的全部 N 帧，每帧 `cond` 和 `x0` 均为 `[64,4]`，候选的数值问题见 [量化验收快照](../quantization/README.md#验收快照)。
- **本机推理对比**用 `PYTHONPATH=. python scripts/test_distill_inference.py --prompt_wav ../assets/zero_shot_prompt.wav --prompt_text "$(cat ../assets/zero_shot_prompt.txt)"`。脚本只报告生成耗时和音频统计。基线走教师 + CFG 双前向，再加载学生切到 `distill_solver`。`--dit_weights ""` 不加载学生，只切换求解器（零初始化学生 == 教师条件分支），用于训练前核对接线。推理须保持 `distill_use_dt=False`（学生恒以 dt=0 训练），并传 `cfg_value=2.0`。
- **评测**用 `scripts/gen_cv3_audio.py` 生成 CV3-Eval 音频，再按[评测流程](../eval/README.md)用 `eval_all.sh` 计算 CER/WER、SIM、DNSMOS。输出为 44.1 kHz，评分模型的输入为 16 kHz，核对各脚本是否自行重采样。

```python
from safetensors.torch import load_file

path = "/data/models/voxcpm1.5-0.5b-distill/k12_single_v1/final/model.safetensors"
decoder = tts.tts_model.feat_decoder
decoder.estimator.load_state_dict(load_file(path), strict=True)
decoder.use_distill_solver = True
decoder.distill_use_dt = False
# 生成时传入 cfg_value=2.0, inference_timesteps=10
```

## 数据与实现参考

### 语料明细

#### K12 教材 TTS（当前训练数据）

| 项目 | 数值 |
|---|---|
| 来源 | `/data/datasets/cfg-distill/voxcpm1.5/k12_tts_out/`，由 `k12_tts_input.json`（246,156 条教材分块）合成，已合成 97,777 条 |
| 音频 | 44.1 kHz mono PCM16，单一音色；中位 6.0 秒，范围 0.7～16.3 秒 |
| 文本 | `final` 字段（规整后实际合成文本）；中文 83%、英文 17%（英文主要为小学英语教材） |
| 学段 | 小学 43,651 条、初中 50,391 条（按保留下来的 94,042 条计） |
| 保留 | 94,042 条 / 161.7 小时（3,735 条短于 1 秒被过滤） |
| 时长分布 | 标题、标签类短句占约四分之一，正文中位 32 字 |

文本以教材正文、标题、列表项为主，与通用朗读语料相比缺少对话和长句；评测时应以 K12 教材类文本为主，CV3 通用集只作对照。

#### 五库原始语料（备选配方）

| 数据集 | 语言 | 原始形态 | 原始采样率 | 整理方式 |
|---|---|---|---|---|
| AISHELL-3 | zh | HF parquet 分片 ×45（train 63,262 条） | 44.1kHz（内嵌 wav bytes） | 直接重写为 mono PCM16 |
| LibriTTS | en | tar.gz（train-clean-100/360） | 24kHz | 流式解 tar，`utt.wav` 配同名 `.normalized.txt`，soxr 重采样 |
| VCTK | en | webdataset tar ×12 | 48kHz flac | 按 basename 聚合 `.flac`/`.txt`/`.speaker_id`，soxr 重采样 |
| WenetSpeech4TTS Premium | zh | tar.gz ×10 | 16kHz | `wavs/` 配 `txts/`，txt 取第 1 行 `uttid\ttext`，soxr 重采样 |
| emilia_en_hq | en | `train/valid.jsonl`（自带 text/speaker/duration/dnsmos）+ `wavs/` 散文件 | 16kHz | 直接读取，soxr 重采样；保留官方验证集 |

Emilia 可用 `--min_dnsmos` 过滤低质量样本，默认关闭。其官方 valid 与 train 说话人不重叠，全部进入验证集。其他数据集各抽取 100 条用于验证。

**带宽风险**：按 0.5B v2 的配比（中文约 1,013 小时、英文约 813 小时），WenetSpeech（950 h）和 Emilia（495 h）合计约 79% 的时长原生只有 16 kHz，重采样到 44.1 kHz 后带宽仍限 8 kHz，与 1.5 AudioVAE 的全带训练分布不同。蒸馏目标由教师在同一批隐变量上给出，学生学到的是教师在这批隐变量上的行为；推理时全带提示音频的隐变量分布与之有偏。是否采用这套配方待定。

### LMDB 存储与合并

- **布局**按每块最多 1,024 个 patch 打包，键为 `blk_%08d`，值按 `mu | x1 | cond | mask` 顺序存放 BF16 原始字节。各张量形状见[预计算表](#2-预计算-dit-条件)，以 `__meta__.json` 为准。
- **多卡预计算**可按时长排序后交错拆分清单，每张卡使用独立输出目录。合并时将另一目录中的 LMDB 分片移入主目录，如 `part_01`。保留本地块键，更新分片的 `__part_lo__`、`__part_hi__`（全局 patch 区间）、`__key_off__`（全局起始块号）和 `__done__`，同步核对总量。共享盘上逐块复制曾导致进程长时间阻塞。
- **末块计数**以每块实际的 `_n` 为准。`BlockConditionDataset` 用前缀和 `cum` 定位，`BlockShuffleSampler` 在块间和块内打乱。核对有效总量用 `cum[-1]`。
- `/data/datasets/cfg-distill/{train,train_v2,train_prompt_v2}` 是 0.5B 的旧 LMDB（`(64,2)`，共 1.8 TB），保留作对照，不能用于 1.5。

### cfg_mlp 的实际行为

`cfg_mlp` 是 `Linear(1024,1024) → SiLU → Linear(1024,1024)`，`init_cfg_embedding_zero()` 把四个参数全部置零，输出加在首 token 的时间条件上。全部置零后，`linear_1` 的梯度经 `linear_2.weight = 0` 被截断，`linear_2.weight` 的梯度因 `SiLU(0) = 0` 也为零，**只有 `linear_2.bias` 会更新**。在役 0.5B 学生的两个检查点（140k、644k final）均如此：`linear_1.*` 与 `linear_2.weight` 精确为零，`linear_2.bias` 绝对值上限约 0.03。

由于训练只用单一 `w = 2.0`，`cfg_mlp` 能学到的本来就只是一个常数向量，换一种初始化也不改变模型类；蒸馏效果来自主干学会了 CFG 组合场。因此对按本流程训出的学生，推理时 `cfg_value` 的取值不影响蒸馏路径的数值（零初始化下实测 `distill(cfg=1.0)` 与 `distill(cfg=2.0)` 逐样本相同）。`cfg_value` = 训练 `w` 保留为接口约定；若将来要让 `w` 真正起作用，需要多 `w` 训练并改为只零初始化第二层。

### 排查训练异常

| 现象 | 检查方法 |
|---|---|
| 新训练首步 loss 偏离基准 | 官方整模含 `feat_decoder.estimator.` 前缀。检查 `load_dit_weights` 剥除前缀后是否覆盖所有非 `cfg_mlp` 键（`matched=87 missing=4`），避免宽松加载掩盖漏载。 |
| 续训学习率提前接近零 | 对照总步数与恢复步数。调度器若先恢复状态再快进，会重复累计步数。 |
| 热启动后 loss 突升 | 核对教师副本是否来自官方权重。曾因教师也加载学生权重，loss 从约 0.03 跳到 0.7。 |
| 训练 loss 低，合成错误多 | 用 ASR 评测完整生成结果。单独计算速度场 MSE 时按有效 mask 归一化，历史样本中约 26% 为填充，计入后 MSE 曾虚高约 3 倍。 |
| 预计算报采样率不符 | 清单里的 wav 不是 44.1 kHz，多半是用了 0.5B 时代的 `tts-data/processed`；用 `prepare_tts_data.py` 指定全新 `--out_dir` 重新整理。 |
| GPU 空闲，训练降到 1～2 it/s | 检查机械盘是否同时进行同步或打包。冒烟时 B=256、4 worker 约 8.7 it/s。 |

### 源码入口

| 任务 | 入口 |
|---|---|
| K12 TTS 清单 | [build_k12_manifest.py](scripts/build_k12_manifest.py)（原地引用 44.1 kHz wav，同 speaker 配 ref） |
| 整理语料、子集模式 | [prepare_tts_data.py](scripts/prepare_tts_data.py)（`--subset_manifest`、`_mode.json` 护栏、大缓冲 tar 流） |
| 清单和参考音频打包 | [数据集](voxcpm/training/data.py)、[打包器](voxcpm/training/packers.py) |
| 提取并缓存条件 | [compute_dit_conditions](voxcpm/model/voxcpm.py)、[预计算脚本](scripts/precompute_dit_conditions.py) |
| 初始化和训练 | [cfg_mlp](voxcpm/modules/locdit/local_dit.py)、[训练脚本](scripts/train_voxcpm_distill.py)、[加载器](voxcpm/model/loader.py) |
| 教师目标和学生采样 | [compute_cfg_distill_loss 与 distill_solver](voxcpm/modules/locdit/unified_cfm.py)、[生成参数传递](voxcpm/model/generation.py) |
| 推理对比与评测生成 | [test_distill_inference.py](scripts/test_distill_inference.py)、[gen_cv3_audio.py](scripts/gen_cv3_audio.py) |

## 历史附录：VoxCPM-0.5B v2

以下记录只对应 VoxCPM-0.5B（patch 2、4 层 DiT、16 kHz、教师 `/data/models/VoxCPM-0.5B`），保留作校准依据和对照。在役学生权重 `/data/models/voxcpm1-0.5b-cfg-distill/voxcpm-dit-distill-v2-140k-best.safetensors`（55 张量）。

**训练配置**：`--w 2.0 --batch_size 256 --num_iters 644640 --num_workers 16 --learning_rate 2.5e-5 --cfg_lr_mult 10 --warmup_steps 500 --t_sampling uniform`，单个余弦周期约 2 epoch，首步 loss 约 0.12（约 0.04 表示权重漏载）。单卡 B=256 约 21 it/s。v2 缓存共 82,513,240 个有效 patch，80,580 块，约 228 GB；整理后的 16 kHz wav 约 199 GB。

**v2 评测（2026-10-16，CV3-Eval zero-shot，seed 42）**。中文看 CER，英文看 WER，均为百分数；SIM 和 DNSMOS 越高越好。

| 权重 | 约合 epoch | zh CER | en WER | 均值 |
|---|---:|---:|---:|---:|
| 教师 | — | 3.39 | 3.81 | 3.60 |
| 64k | 0.20 | **3.26** | 5.07 | 4.16 |
| **140k** | **0.43** | 3.34 | **4.81** | **4.08** |
| 320k | 1.00 | 3.39 | 5.10 | 4.24 |
| final（644,640 步） | 2.00 | 3.43 | 5.00 | 4.21 |

| 子集 | CER 或 WER（教师 / final） | 差值 | SIM（教师 / final） | DNSMOS（教师 / final） |
|---|---:|---:|---:|---:|
| zh（500） | 3.39 / 3.43 | +0.04 | 72.33 / 70.88 | 3.697 / 3.669 |
| en（500） | 3.81 / 5.00 | +1.19 | 67.83 / 65.94 | 3.590 / 3.582 |
| hard_zh（60） | 8.18 / 10.04 | +1.86 | 69.25 / 66.78 | 3.626 / 3.489 |
| hard_en（64） | 5.77 / 10.43 | +4.66 | 64.91 / 64.05 | 3.684 / 3.638 |

140k 补评：hard_zh CER 12.08 / SIM 65.28 / DNSMOS 3.423；hard_en WER 8.76 / 62.34 / 3.650。中英综合优先选 140k，相对教师中文低 0.05 个百分点、英文高 1.00 个百分点；英文和困难集始终弱于教师，怀疑与训练（ref_audio 配对率 97.8%，实际使用量未核对）和克隆推理的提示分布差异有关。

**语料统计（2026-10-14）**：

| 数据集 | 条数 | 时长(h) | speaker 数 | ref_audio 配对率 |
|---|---:|---:|---:|---:|
| AISHELL-3 | 63,262 | 63.2 | 174 | 99.9% |
| LibriTTS (clean-100+360) | 142,863 | 243.2 | 1,147 | 99.8% |
| VCTK | 84,128 | 78.6 | 104 | 100% |
| WenetSpeech4TTS Premium | 407,492 | 949.9 | 44,886（视频级伪 speaker） | 95.8% |
| emilia_en_hq | 178,991 | 494.7 | 8,434 | 98.2% |
| **合计 train** | **875,093** | **1825.5** | | 97.8% |

**更早的实验**：旧版使用约 69.7 万条样本，single 采用 140k 步、batch 256、学习率 5e-5；分阶段重启学习率后中文 CER 曾从 3.48 升至 3.64，因此 v2 沿用单周期调度，加入 Emilia，将英文占比从约 24% 提至 45%，并调低学习率。旧轮（`~/code/voxcpm-cv3-eval`，英文基线有 5 条静音失败）CER/WER：

| 子集 | 基线 | 20k | 100k(两阶段) | 200k | refine(三阶段) | single |
|---|---:|---:|---:|---:|---:|---:|
| zh (500) | 3.40 | 3.48 | 3.64 | 3.66 | 3.42 | 3.41 |
| en (500) | 4.49 | 5.10 | 4.94 | 5.13 | 5.56 | 5.12 |
| hard_zh (60) | 8.20 | 10.00 | 9.44 | 11.59 | 12.23 | 10.76 |
| hard_en (64) | 8.10 | 12.21 | 10.93 | 12.31 | 7.81 | 13.07 |
