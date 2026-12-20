# eval/ — VoxCPM 端侧输出 CV3-Eval 评测

对设备端（SM6650 / Snapdragon 6 Gen 4 等 Android 平板）`tts-bin` 生成的音频，按
CV3-Eval 协议计算三项客观指标：

> 代码、缓存的音色特征和历史基线均对应 VoxCPM-0.5B（16 kHz，`prompt_feat [T_a,2,64]`）。VoxCPM1.5 输出 44.1 kHz、`prompt_feat [T_a,4,64]`，`data/prompt_feats/` 须重新提取，评分工具的输入采样率须核对，见[迁移说明](../docs/migration-voxcpm1.5.md#34-eval)。


| 指标            | 工具                                          | 说明                       |
| ------------- | ------------------------------------------- | ------------------------ |
| CER / WER (%) | Paraformer-zh（zh 系）/ Whisper large-v3（en 系） | 内容一致性，逐条错误率取均值（官方口径）     |
| SIM (×100)    | ERes2Net (voxceleb)                         | 生成音频与 prompt 音色的说话人余弦相似度 |
| DNSMOS        | Microsoft DNSMOS onnx                       | 无参考音质，P808_MOS           |


参考清单、音色特征和说话人嵌入随仓库分发。评分权重不入库。评测入口会自动准备权重，也可在 `eval/` 执行
`bash scripts/fetch_models.sh`，从 Microsoft DNS-Challenge 和 ModelScope 下载约 27 MiB
的 DNSMOS 和 ERes2Net 权重并校验 SHA-256。已有文件只校验。离线环境可将已校验的
`eval/models/` 按原路径复制到目标机。ASR 模型另在首次评分时自动下载。

## 目录结构

```
eval/
├── eval_all.sh                    # 评分总入口（WER/CER + SIM + DNSMOS + 汇总）
├── pyproject.toml                 # uv 依赖（torch 走 cu128 索引）
├── data/
│   ├── zero_shot/<lang>/          # CV3-Eval 清单：text / prompt_text / prompt_wav.scp
│   ├── manifests/<lang>.tsv       # 设备推理清单 uttid → prompt_text → text
│   ├── prompt_feats/<lang>/       # prompt latent npz（1124 条，~26MB）。现有缓存为 VoxCPM-0.5B 的 [T_a,2,64]，VoxCPM1.5 须重提为 [T_a,4,64]
│   └── prompt_embs/<lang>.npz     # ERes2Net prompt embedding（SIM 用，替代 225MB 音频）
├── models/                        # ERes2Net ckpt + DNSMOS onnx（~27MB）
├── third_party/speakerlab/        # 3D-Speaker（Apache-2.0）
├── scripts/
│   ├── device_eval.sh             # 设备端批量推理编排 push/start/status/pull/stop
│   ├── run_device.sh.tmpl         # 设备端 runner 模板（__MODEL__ 占位）
│   ├── precompute_prompt_embs.py  # 重算 data/prompt_embs（需 CV3-Eval 音频，一次性）
│   ├── score_wer.sh / run_asr.py / build_eval_list.py / average_wer.py
│   ├── eval_speaker_similarity.py # SIM（--prompt-embs 读缓存，--prompt-wavs 在线算）
│   └── dnsmos_local_wavscp.py
└── results/                       # 评测产物（gitignore）
```

`<lang>` ∈ {zh: 500 条, en: 500 条, hard_zh: 60 条, hard_en: 64 条}。

## 环境安装

需要 [uv](https://docs.astral.sh/uv/)、Python ≥3.10、NVIDIA GPU（ASR/SIM 用）。

```bash
cd eval
uv venv .venv --python 3.10
uv sync
source .venv/bin/activate
```

- torch 固定为 cu128 wheel（Blackwell 必需；其他显卡把 `pyproject.toml` 中
`[[tool.uv.index]]` URL 改为 `https://download.pytorch.org/whl/cu126`（或 `/cpu`））
- `jiwer` 必须钉 3.0.4（`run_asr.py` 用 `compute_measures`，jiwer 4.x 已移除该 API）；
`onnxruntime<1.24`（1.24 起无 cp310 wheel）
- 首次评分会自动下载 ASR 模型（仅一次）：Whisper large-v3 → `~/.cache/whisper`
（Azure CDN，国内一般直连）；Paraformer-zh → modelscope 缓存（国内直连）
- 若 `~/.local` 有同名包，建议 `export PYTHONNOUSERSITE=1` 保证环境纯净



## 使用：三步流程

### 1. 在 SM6650 上核对配置

`scripts/device_eval.sh` 仅用于 SM6650。先按[推理说明](../inference/README.md#sm6650-部署与合成)部署程序、动态库和模型。用本轮评测的配置通过[设备 L4](../inference/README.md#sm6650-l4-对拍)，核对[影子派生日志](../docs/shadow-weights.md#在役配置与日志)。批量脚本不会自动跑 L4，也不会替换设备上已有的同名模型。

质量评测使用原速，固定 `--seed 42 --timesteps 10 --cfg 2.0 --threads 3 --backend cpu --disable-time-stretch`，通过 `OMP_NUM_THREADS=3 taskset e0` 绑定 CPU5～7。双 LM 单步沿用 `tts-bin` 默认配置。VoxCPM1.5 官方 DiT 的影子配置待定，以下先设 `DIT_QC=off`；VoxCPM-0.5B 蒸馏版用 `DIT_QC=cpu_q4 DIT_QC_SCOPE=mlp`，只重排已有的 9 个 Q8_0 矩阵。

### 2. 批量合成并取回音频

先确认上一轮已停止且音频已取回。`push` 会替换设备上的参考特征、清单和运行脚本。对照实验可在这一步前改用其他 `DIT_QC` 或 `PREFILL_QC`，并按该配置复验 L4。

从仓库根目录进入 `eval/`，后续命令在同一 Bash 会话执行。

```bash
cd eval && source .venv/bin/activate
export EVAL_LANG=hard_zh MODEL=voxcpm1.5-0.5b-distill-unified-q4_0.gguf
export DIT_QC=off DIT_QC_SCOPE=mlp DIT_QC_LAYERS= PREFILL_QC=cpu_q8 TIMESTEPS=10
export RESULTS_ROOT="$PWD/results/${MODEL%.gguf}/${DIT_QC}-${DIT_QC_SCOPE}-${PREFILL_QC}-$(date +%Y%m%d-%H%M%S)"
bash scripts/device_eval.sh push
```

设备有运行中的任务时，`push` 和 `start` 会失败，`FRESH=1` 也不会清空输出。脚本分别记录已推送配置和音频来源，按子集、模型文件名、影子参数和步数校验。旧版无来源标记的音频请先用 `adb pull /data/local/tmp/voxcpm-mp/eval/out` 单独备份，确认来源后再评分。

**新一轮的 `FRESH=1` 会清空设备评测目录中的输出和完成标记。** 切换子集、构建或配置时从 `export EVAL_LANG` 开始重新配置和推送。续跑同一轮时沿用原来的 `RESULTS_ROOT`，执行 `bash scripts/device_eval.sh start`，省略 `FRESH=1`。

```bash
FRESH=1 bash scripts/device_eval.sh start
bash scripts/device_eval.sh status
```

重复查看 `status`，确认出现 `ALL_DONE` 且完成数与清单一致后再取回音频。中断时也要执行 `stop` 恢复 walt。`pull` 跳过本地已存在的同名 WAV，因此不同轮次要使用独立目录。

```bash
bash scripts/device_eval.sh stop
bash scripts/device_eval.sh pull
adb pull /data/local/tmp/voxcpm-mp/eval/run_eval.sh "$RESULTS_ROOT/"
```

### 3. 在主机评分

```bash
bash eval_all.sh --decode-root "$RESULTS_ROOT/zero_shot" --langs "$EVAL_LANG"
```

多卡 ASR 可加 `--asr-njobs N`。每个子集的 `wav_res_ref_text.wer`、`spk_simi_scores.txt`、`mos.csv` 和 `dnsmos_mean.txt` 位于 `$RESULTS_ROOT/zero_shot/$EVAL_LANG/`。比较结果时一并保留构建版本、对应的 L4 日志和本轮 `run_eval.sh`。相同模型名和启动参数在[精度保护生效前后](../docs/quantization-qa.md#43-蒸馏-dit-精度保护)可能对应不同的实际精度。

## 历史基线（SM6650 实测，2026-10；产物已下线，仅作质量记录）

下表和下一节均为 VoxCPM-0.5B 的记录。VoxCPM1.5 适配后按同一流程重评，另开小节记录，不与本节数值直接比较。

**voxcpm-0.5b-unified-dit-offline-calib-q8_0.gguf**（ts=6 cfg=2.0 seed=42，产物管线已下线）：


| 子集           | CER/WER (%) | SIM ×100 | DNSMOS  |
| ------------ | ----------- | -------- | ------- |
| zh (500)     | 3.945       | 69.74    | 3.732   |
| en (500)     | 5.711       | 66.23    | 3.649   |
| hard_zh (60) | *8.865*     | *66.31*  | *3.672* |
| hard_en (64) | 7.666       | 64.11    | 3.789   |




## 已知问题：固定 seed 下的「静音崩坏」

以下现象、比例和重试台账来自 VoxCPM-0.5B。VoxCPM1.5 须在完整评测后确认是否仍存在，RMS 自检和 seed 重试建议继续适用。

固定 seed=42 批量生成时，约 0.6% 样本（1124 条中 7 条：zh 1、en 5、hard_zh 1，
另有 hard_zh 2 条部分前导静音）触发生成失败：AR 陷入持续解码**近静音 latent**
（时长正常甚至偏长、RMS ≈0.001–0.006、stop 不触发），ASR 转写为空导致 CER≈100%。
实证（hard_zh 逐条消融）：

- 失败由 **(特定文本+prompt 音色) × seed** 组合触发，换 seed 可恢复
（uttid_2/43/45 换 seed=123 全部正常，整子集 CER 13.0 → 8.87；但见下文修订：
恢复是概率性的，顽固组合需逐个试多个 seed）
- 与 timesteps 关系不大（ts=10 仅救回 1/3）
- 剔除静音失败后模型本体精度无退化：en 4.76 ≈ FP16 GPU 4.71，zh 3.75 ≈ q4_0 3.79

**建议**：产品侧对输出做 RMS 自检（成本毫秒级），低于阈值（如 0.02）按 seed 列表逐个重试。

### 蒸馏 q4_0 zh 子集实测与 seed 重试复盘（2026-10-19）

以下结果早于蒸馏 DiT 精度保护，当前配置需单独评测。当时的蒸馏模型 `voxcpm1-0.5b-distill-unified-q4_0` 的 zh (500) 命中 **7 条崩坏（1.4%）**，
高于旧模型全量 0.6%；其中 uttid_180/250 在 q4_0 与 `__stage2` 两轮独立评测（同 seed=42）
中同条崩坏，属稳定崩坏组合。493 条保持 seed=42，仅对 7 条逐个换 seed 重试，
**zh CER 5.42 → 4.01**（SIM 68.79、DNSMOS 3.707），全部救回。重试台账：

| uttid | seed=42 | 重试路径 | 救回后 CER |
| ---- | ---- | ---- | ---- |
| 180 / 193 / 220 / 234 | 崩 | 123 | 0.17 / 0.00 / 0.00 / 0.15 |
| 279 | 崩 | 123 → **2025** | 0.00 |
| 233 | 崩 | 123 → **7** | 0.42 |
| 250 | 崩 | 123 → 7 → **1** | 0.11 |

新认知（修订上节「换 seed 100% 恢复」的旧表述）：

- **恢复是概率性的，存在顽固组合**：250 连崩 3 个 seed（42/123/7）才被 seed=1 救回。
  重试策略应是 **seed 递增列表**（42→43→50→123→…逐个试），不是固定重试一次。
- **崩坏有两种形态**：① 全程近静音（RMS≈0.001，整段阈值检测可覆盖）；
  ② 部分前导静音（uttid_279@seed123：前 60% 时长 RMS≈0.001，尾段低电平爬出，
  整段 RMS 0.014 会漏过 0.02 阈值，ASR 幻听为空/错语）。检测建议**前 1–2 s 窗口 RMS**
  与整段 RMS 双条件。
- 旧 seed=42 崩坏样本备份：`results/<model>/zero_shot/zh/wavs_silent_seed42_bak/`。

**评测操作坑**：`device_eval.sh` 的 pull 是「本地已存在即跳过」
（`scripts/device_eval.sh` 的 `[ -f ] || adb pull`），换 seed 重跑后**必须手动逐条
`adb pull` 覆盖**再评分，否则用的仍是旧文件（本次实测踩坑：首次重跑后指标纹丝不动，
排查发现拉回的是旧静音 wav；断点续跑同理依赖 out/ 存在性，混合 seed 时要清楚每条
wav 的 seed 出处，报告口径需注明）。

## 数据再生成（可选）

`data/prompt_feats/` 与 `data/prompt_embs/` 为一次性离线产物，正常使用无需重新生成。
如需换数据集或复现提取过程：

- **prompt_feats**（prompt wav → latent，VoxCPM-0.5B 为 `[T_a,2,64]`，VoxCPM1.5 为 `[T_a,4,64]`）：
`model-export/tools/extract_prompt_feat.py`（需 model-export venv、VoxCPM 原仓和 AudioVAE、GPU；VoxCPM-0.5B 链路另需 ZipEnhancer；`--lang`/`--out-dir` 参数）
- **prompt_embs**（prompt wav → ERes2Net embedding）：本目录环境直接跑
`python scripts/precompute_prompt_embs.py --cv3-root <CV3-Eval 仓库> --lang <lang>`
（需 CV3-Eval 官方仓的 prompt 音频，~225MB）
