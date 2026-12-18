# VoxCPM-0.5B CFG 蒸馏

> 本文的权重、数据和流程只对应 VoxCPM-0.5B（patch 2、4 层 DiT）。VoxCPM1.5 的 DiT 为 8 层、patch 4，现有学生权重和 v2 LMDB 均不可用，重新蒸馏的前提见[迁移说明](../docs/migration-voxcpm1.5.md#35-cfg-distill)。

蒸馏把 LocDiT 每个 Euler 步的有条件、无条件两路计算合成一路。生成一个音频 patch 仍用 10 步，按分支计的 DiT 计算从 20 次降到 10 次。历史克隆测试的端到端加速约为 1.04×，实际收益取决于 DiT 在整条链路中的耗时占比。

| 目标 | 从哪里开始 |
|---|---|
| 已有蒸馏权重，准备导出 GGUF | [接入推理与导出](#接入推理与导出) |
| 已有 v2 LMDB，准备训练或续训 | [配置环境](#配置环境)后直接[训练学生模型](#3-训练学生模型) |
| 从原始语料开始 | [配置环境](#配置环境)后依次完成整理、预计算和训练 |
| 选择部署权重 | [查看同轮评测](#v2-评测与选型) |

**复现 v2 训练**用 644,640 步的单个余弦周期，约 2 个 epoch。**部署优先评估 `step_0140000`**，它在本轮抽测的学生模型中，中英文常规集平均错误率最低。这个检查点取自完整周期中途，直接将 `--num_iters` 改为 140000 会改变学习率曲线。

## 配置环境

以下命令从 `cfg-distill/` 执行。预计算和训练需要 CUDA，默认使用 BF16。教师权重位于 `/data/models/VoxCPM-0.5B`。

```bash
uv sync  # 首次安装，Python >= 3.12
source .venv/bin/activate
```

按已有产物选择起点。下表的规模来自 2026 年 10 月的 v2 实验，供估算磁盘用量。

| 阶段 | 输入 | 输出 |
|---|---|---|
| 整理语料 | `tts-data/raw/` | `tts-data/processed/` 下的音频（约 199 GB）和 JSONL 清单 |
| 预计算 | 训练清单、音频、官方模型 | `cfg-distill-precompute-data-v2/` 下的 LMDB 和 `__meta__.json`（约 228 GB） |
| 蒸馏 | v2 LMDB、官方模型 | `voxcpm1-0.5b-distill/cfg_single_v2/` 下的训练状态和学生 DiT 权重 |

## 复现 v2 训练

### 1. 整理语料

```bash
python scripts/prepare_tts_data.py \
    --raw_dir tts-data/raw --out_dir tts-data/processed --num_workers 8
```

脚本将五个数据集整理为 16 kHz 单声道 PCM16 WAV，保留时长 1–30 秒且文本非空的样本。每行清单包含 `audio`、`text`、`duration` 和 `ref_audio`。参考音频优先从同一说话人的 3–10 秒录音中随机选取，无法配对时留空。WenetSpeech 用视频 ID 代替说话人 ID。

```
tts-data/processed/
  audio/<dataset>/<speaker>/<uttid>.wav              # 16kHz mono wav
  manifests/{aishell3,librilts,vctk,wenetspeech4tts,emilia}.jsonl
  manifests/train.jsonl   # 合并 + shuffle（已剔除 val）
  manifests/val.jsonl     # 官方 valid（emilia）+ 每集随机 100 条
  stats.json              # 条数/时长/过滤计数
```

中断后重跑同一命令即可。脚本复用已有 WAV，并从 `manifests/_partial/<dataset>__<shard>.jsonl` 恢复已完成的分片。各数据集的格式和统计见[语料明细](#语料明细)。

### 2. 预计算 DiT 条件

冻结 FeatEncoder、BaseLM、FSQ、ResidualLM 和投影层，将输出按 patch 缓存。训练时直接读取缓存，省去每轮重复运行 LM 的开销。

```bash
PYTHONPATH=. python scripts/precompute_dit_conditions.py \
    --pretrained_path /data/models/VoxCPM-0.5B \
    --manifest tts-data/processed/manifests/train.jsonl \
    --out_dir cfg-distill-precompute-data-v2 \
    --batch_size 8 --num_workers 8
```

有 `ref_audio` 的样本按 `[103, ref, 104, text, 101, target, 102]` 打包。参考段参与条件计算，预计算脚本在写盘前过滤掉 loss mask 全为零的 patch。

| 张量 | 单个 patch 形状 | 内容 |
|---|---|---|
| `mu` | `(1024,)` | BaseLM 和 ResidualLM 隐状态分别投影后相加 |
| `x1` | `(64, 2)` | 目标音频特征 |
| `cond` | `(64, 2)` | 前一个 patch 的音频特征 |
| `mask` | `(1, 2)` | loss 权重 |

**预计算中断后可能重复部分 patch。** 脚本按已写块数恢复，用时长估算应跳过的行数，与实际保留的 patch 数可能有偏差。需要精确复现时，从空输出目录一次跑完。多卡分片和末块计数见 [LMDB 存储与合并](#lmdb-存储与合并)。

### 3. 训练学生模型

教师始终是官方 DiT 的冻结副本。教师用 CFG-Zero* 的最优缩放系数 `s_star` 组合两路速度场，学生用一次前向拟合该目标。学生从官方权重起步，新增的 `cfg_mlp` 零初始化，初始输出与教师条件分支一致。

```bash
PYTHONPATH=. python scripts/train_voxcpm_distill.py \
    --lmdb_dir cfg-distill-precompute-data-v2 \
    --w 2.0 --batch_size 256 --num_iters 644640 --num_workers 16 \
    --learning_rate 2.5e-5 --cfg_lr_mult 10 --warmup_steps 500 \
    --t_sampling uniform \
    --save_path ./voxcpm1-0.5b-distill/cfg_single_v2
```

训练整个学生 DiT，保持 `--train_cfg_only` 关闭。时间步均匀采样以覆盖积分起点附近的大 t，`cfg_mlp` 学习率为主干的 10 倍。若用 `--init_dit` 热启动，只替换学生权重。

- **新训练先看首步 loss**。v2 首批约为 **0.12**。若约为 **0.04，立即停训**，检查官方权重路径和键名覆盖情况。旧数据的 0.177 不适用于 v2。
- **续训时核对 step 和学习率**。重跑同一命令会自动读取 `latest.pt`，恢复学生与优化器，并按当前总步数重放调度器。数据顺序不恢复。要独立开新实验，请换用新的 `--save_path`。
- **结束时检查日志**。确认跑满计划步数且没有 `DIVERGED`。触发发散保护也会写出 `final/`。

| 保存目录下的文件 | 默认写入时机 | 用途 |
|---|---|---|
| `latest.pt` | 每 200 步滚动更新 | 断点续训 |
| `step_0140000/model.safetensors` 等 | 每 2,000 步 | 评测和部署选型 |
| `final/model.safetensors` | 训练结束或触发发散保护 | 核对训练状态后评测 |

## 接入推理与导出

训练产物只包含学生 DiT 的 estimator 权重，键名不带 `feat_decoder.estimator.` 前缀，包含 `cfg_mlp`。其余模块继续使用官方权重。

- **导出 GGUF** 时按[仓库导出流程](../README.md#从模型导出到端侧合成)操作。核对 [`DISTILL_DIT_SAFETENSORS`](../model-export/tools/common.py) 指向的文件，确保导出和 `tools.verify_distill` 使用同一份学生权重。
- **验证端侧精度**时，先核对[蒸馏 DiT 的影子权重](../docs/shadow-weights.md#蒸馏-dit-的精度保护)。更换学生检查点后，用同一检查点生成[开环参考](../model-export/README.md#蒸馏-dit-开环参考)，再按[专项验收](../docs/quantization-qa.md#67-蒸馏-dit-专项验收)检查逐帧结果和设备 L4。
- **检查 Python 接线**时，以下片段假设已用官方权重初始化 `tts`。学生训练时的 dt 嵌入输入恒为零，推理须保持 `distill_use_dt=False`，并让 `cfg_value` 等于训练的 `w`。

```python
from safetensors.torch import load_file

path = "voxcpm1-0.5b-distill/cfg_single_v2/step_0140000/model.safetensors"
decoder = tts.tts_model.feat_decoder
decoder.estimator.load_state_dict(load_file(path), strict=True)
decoder.use_distill_solver = True
decoder.distill_use_dt = False
# 生成时传入 cfg_value=2.0, inference_timesteps=10
```

接线示例见 [CV3 音频生成脚本](scripts/gen_cv3_audio.py)和[基线对比脚本](scripts/test_distill_inference.py)。端侧合成和 RTF 测量使用 [`tts-bin`](../inference/README.md) 和克隆提示音频特征。

## v2 评测与选型

2026-10-16 在 CV3-Eval zero-shot 上使用固定 seed 42，按[本仓库评测流程](../eval/README.md)用 `eval_all.sh` 评测。教师基线与学生同轮生成。中文看 CER，英文看 WER，均以百分数表示，越低越好。SIM 和 DNSMOS 越高越好。

### 常规集选检查点

中文和英文各 500 条，均值为两项错误率的算术平均。表中保留实验记录的精度。

| 权重 | 约合 epoch | zh CER | en WER | 均值 |
|---|---:|---:|---:|---:|
| 教师 | — | 3.39 | 3.81 | 3.60 |
| 64k | 0.20 | **3.26** | 5.07 | 4.16 |
| **140k** | **0.43** | 3.34 | **4.81** | **4.08** |
| 320k | 1.00 | 3.39 | 5.10 | 4.24 |
| final（644,640 步） | 2.00 | 3.43 | 5.00 | 4.21 |

- 中英综合优先选 **140k**。相对教师，中文低 0.05 个百分点，英文高 1.00 个百分点。若只看常规中文，64k 最低。
- 在这些检查点中，中文 CER 随步数上升，英文 WER 始终高于教师。英文 SIM 为 65.9–66.3，DNSMOS 为 3.57–3.58，随步数变化较小。

### 完整评测与困难集

各指标按「教师 / final」排列，差值为 final 减教师，单位为百分点。

| 子集 | CER 或 WER | 差值 | SIM | DNSMOS |
|---|---:|---:|---:|---:|
| zh（500） | 3.39 / 3.43 | +0.04 | 72.33 / 70.88 | 3.697 / 3.669 |
| en（500） | 3.81 / 5.00 | +1.19 | 67.83 / 65.94 | 3.590 / 3.582 |
| hard_zh（60） | 8.18 / 10.04 | +1.86 | 69.25 / 66.78 | 3.626 / 3.489 |
| hard_en（64） | 5.77 / 10.43 | +4.66 | 64.91 / 64.05 | 3.684 / 3.638 |

140k 补评结果如下。两个困难集的样本量小，且与 final 相比优劣方向相反，仅作风险提示。部署 140k 时尤其要复核困难中文的音质。

| 子集 | CER 或 WER | SIM | DNSMOS |
|---|---:|---:|---:|
| hard_zh | 12.08 | 65.28 | 3.423 |
| hard_en | 8.76 | 62.34 | 3.650 |

训练与克隆推理的提示音频分布差异可能影响英文和困难集表现。当前脚本支持 `ref_audio`，清单配对率无法证明历史训练缓存实际使用了多少参考音频。验证这一假设需核对预计算日志和对应清单。

## 数据与实现参考

### 语料明细

| 数据集 | 语言 | 原始形态 | 原始采样率 | 整理方式 |
|---|---|---|---|---|
| AISHELL-3 | zh | HF parquet 分片 ×45（train 63,262 条） | 44.1kHz（内嵌 wav bytes） | 解码 bytes → 重采样 |
| LibriTTS | en | tar.gz（train-clean-100/360） | 24kHz | 流式解 tar，`utt.wav` 配同名 `.normalized.txt` |
| VCTK | en | webdataset tar ×12 | 48kHz flac | 按 basename 聚合 `.flac`/`.txt`/`.speaker_id` |
| WenetSpeech4TTS Premium | zh | tar.gz ×10 | 16kHz（原生，无需重采样） | `wavs/` 配 `txts/`，txt 取第 1 行 `uttid\ttext` |
| emilia_en_hq | en | `train/valid.jsonl`（自带 text/speaker/duration/dnsmos）+ `wavs/` 散文件 | 16kHz（原生） | 直接复制音频，保留官方验证集 |

Emilia 可用 `--min_dnsmos` 过滤低质量样本，默认关闭。其官方 valid 与 train 说话人不重叠，全部进入验证集。其他数据集各抽取 100 条用于验证。

2026-10-14 统计如下。各数据集行包含验证样本，合计行只计训练集，中文约 1,013 小时，英文约 813 小时。

| 数据集 | 条数 | 时长(h) | speaker 数 | ref_audio 配对率 |
|---|---:|---:|---:|---:|
| AISHELL-3 | 63,262 | 63.2 | 174 | 99.9% |
| LibriTTS (clean-100+360) | 142,863 | 243.2 | 1,147 | 99.8% |
| VCTK | 84,128 | 78.6 | 104 | 100% |
| WenetSpeech4TTS Premium | 407,492 | 949.9 | 44,886（视频级伪 speaker） | 95.8% |
| emilia_en_hq | 178,991 | 494.7 | 8,434 | 98.2% |
| **合计 train** | **875,093** | **1825.5** | | 97.8% |

### LMDB 存储与合并

v2 缓存共 82,513,240 个有效 patch，80,580 块。历史数据分三部分，A 约 26.4M、B 保留前缀约 38.6M、C 重算约 17.5M。

- **布局**按每块最多 1,024 个 patch 打包，键为 `blk_%08d`，值按 `mu | x1 | cond | mask` 顺序存放 BF16 原始字节。各张量在[单个 patch 形状](#2-预计算-dit-条件)前增加块内 patch 数这一维，详见 `__meta__.json`。
- **多卡预计算**可按时长排序后交错拆分清单，每张卡使用独立输出目录。合并时将另一目录中的 LMDB 分片移入主目录，如 `part_01`。保留本地块键，更新分片的 `__part_lo__`、`__part_hi__`（全局 patch 区间）、`__key_off__`（全局起始块号）和 `__done__`，同步核对总量。共享盘上逐块复制曾导致进程长时间阻塞。
- **末块计数**以每块实际的 `_n` 为准。`BlockConditionDataset` 用前缀和 `cum` 定位，`BlockShuffleSampler` 在块间和块内打乱。历史上一个分片末块只有 999 个 patch，按满块计算多出 25 个空槽，导致约 309k 步时越界。核对有效总量用 `cum[-1]`。

### 排查训练异常

| 现象 | 检查方法 |
|---|---|
| 新训练首步 loss 异常低 | 官方整模含 `feat_decoder.estimator.` 前缀。检查 `load_dit_weights` 剥除前缀后是否覆盖所有非 `cfg_mlp` 键，避免宽松加载掩盖漏载。 |
| 续训学习率提前接近零 | 对照总步数与恢复步数。调度器若先恢复状态再快进，会重复累计步数。 |
| 热启动后 loss 突升 | 核对教师副本是否来自官方权重。曾因教师也加载学生权重，loss 从约 0.03 跳到 0.7。 |
| 训练 loss 低，合成错误多 | 用 ASR 评测完整生成结果。单独计算速度场 MSE 时按有效 mask 归一化，历史样本中约 26% 为填充，计入后 MSE 曾虚高约 3 倍。 |
| GPU 空闲，训练降到 1–2 it/s | 检查机械盘是否同时进行同步或打包。历史单卡 B=256 约 21 it/s，16 个 worker 略快于 8 个。 |

### 源码入口

| 任务 | 入口 |
|---|---|
| 清单和参考音频打包 | [整理语料](scripts/prepare_tts_data.py)、[数据集](voxcpm/training/data.py)、[打包器](voxcpm/training/packers.py) |
| 提取并缓存条件 | [compute_dit_conditions](voxcpm/model/voxcpm.py)、[预计算脚本](scripts/precompute_dit_conditions.py) |
| 初始化和训练 | [cfg_mlp](voxcpm/modules/locdit/local_dit.py)、[权重加载](voxcpm/model/loader.py)、[训练脚本](scripts/train_voxcpm_distill.py) |
| 教师目标和学生采样 | [compute_cfg_distill_loss 与 distill_solver](voxcpm/modules/locdit/unified_cfm.py)、[生成参数传递](voxcpm/model/generation.py) |

## 历史实验附录

旧版使用约 69.7 万条样本，single 采用 140k 步、batch 256、学习率 5e-5。分阶段重启学习率后，中文 CER 曾从 3.48 升至 3.64，因此 v2 沿用单周期调度，加入 Emilia，将英文占比从约 24% 提至 45%，并调低学习率。

旧轮使用 `~/code/voxcpm-cv3-eval`，英文基线有 5 条静音失败，v2 同轮基线无失败。跨轮比较请分别参考各自的教师基线。下表保留旧轮 CER/WER（%）。

| 子集 | 基线 | 20k | 100k(两阶段) | 200k | refine(三阶段) | **single** |
|---|---:|---:|---:|---:|---:|---:|
| zh (500) | 3.40 | 3.48 | 3.64 | 3.66 | 3.42 | **3.41** |
| en (500) | 4.49 | 5.10 | 4.94 | 5.13 | 5.56 | 5.12 |
| hard_zh (60) | 8.20 | 10.00 | 9.44 | 11.59 | 12.23 | 10.76 |
| hard_en (64) | 8.10 | 12.21 | 10.93 | 12.31 | 7.81 | 13.07 |

旧轮 single 的中英文均值为 4.27。若复查旧版英文结果，100k 的权重目录为 `cfg/final_100k_best/`。
