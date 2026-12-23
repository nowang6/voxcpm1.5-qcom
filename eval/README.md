# VoxCPM1.5 端侧 CV3-Eval 评测

对设备端（SM6650 / Snapdragon 6 Gen 4 等 Android 平板）`tts-bin` 生成的音频，按
CV3-Eval 协议计算三项客观指标：

> 默认评测 CFG-QAT `pfull-a12`，仅开启 DiT MLP 重排。SM6650 已于 2026-12-22 以旧部署 `dit_fsq_lm10` 通过 L2 和 L4（[复测记录](../docs/architecture.md#76-sm6650-复测记录voxcpm152026-12-22)）；P-full + A12 已于 2026-12-23 在 SM6650 完成实机验收与 124 条困难集评分（[双板验收记录](../docs/performance-and-acceptance.md#sm6650-流式回归)）。


| 指标            | 工具                                          | 说明                       |
| ------------- | ------------------------------------------- | ------------------------ |
| CER / WER (%) | Paraformer-zh（zh 系）/ Whisper large-v3（en 系） | 内容一致性，逐条错误率取均值（官方口径）     |
| SIM (×100)    | ERes2Net (voxceleb)                         | 生成音频与 prompt 音色的说话人余弦相似度 |
| DNSMOS        | Microsoft DNSMOS onnx                       | 无参考音质，P808_MOS           |


参考清单、音色特征和说话人嵌入随仓库分发。评分权重不入库。评测入口会自动准备权重，也可在 `eval/` 执行
`bash scripts/fetch_models.sh`，从 Microsoft DNS-Challenge 和 ModelScope 下载约 27 MiB
的 DNSMOS 和 ERes2Net 权重并校验 SHA-256。已有文件只校验。离线环境可将已校验的
`eval/models/` 按原路径复制到目标机。ASR 模型另在首次评分时自动下载。

## 固定种子下的静音排查

旧 VoxCPM-0.5B 在 seed 42 下曾出现全程或前段近静音。基线为 7/1124（约 0.6%），旧 CFG 单分支模型中文集为 7/500（1.4%）。这些比例不能外推到 VoxCPM1.5，当前版本仍待实测。

1. ASR 转写为空、CER 接近 100% 时，核对原 WAV、时长和 stop 日志。旧样本有时持续解码到上限，归一化 PCM 的 RMS 约为 0.001～0.006。
2. 分别测前 1～2 秒（短句取可用长度）和整段 RMS。任一偏低都要复听，尤其注意前段静音而尾段恢复的样本。0.02 可作为初筛参考，不能据此自动剔除样本。
3. 保留固定 seed 的原始评分与失败样本。诊断时固定文本、音色、模型和其他参数，按 42 → 123 → 2025 → 7 → 1 逐个试验。每次用独立输出目录，记录样本 ID、seed、两段 RMS、stop 和转写，防止断点续跑复用旧 WAV。重试结果单列，若持续失败，再对照同源参考与未量化模型。

## 目录结构

```
eval/
├── eval_all.sh                    # 评分总入口（WER/CER + SIM + DNSMOS + 汇总）
├── pyproject.toml                 # uv 依赖（torch 走 cu128 索引）
├── data/
│   ├── zero_shot/<lang>/          # CV3-Eval 清单：text / prompt_text / prompt_wav.scp
│   ├── manifests/<lang>.tsv       # 设备推理清单 uttid → prompt_text → text
│   ├── prompt_feats/<lang>/       # 1124 条 VoxCPM1.5 音色特征，float32 [T_a,4,64]
│   └── prompt_embs/<lang>.npz     # ERes2Net prompt embedding（SIM 用，替代 225MB 音频）
├── models/                        # ERes2Net ckpt + DNSMOS onnx（~27MB）
├── third_party/speakerlab/        # 3D-Speaker（Apache-2.0）
├── scripts/
│   ├── device_eval.sh             # 设备端批量推理编排 push/start/status/pull/stop
│   ├── run_device.sh.tmpl         # 设备端 runner 模板（__MODEL__ 占位）
│   ├── precompute_prompt_embs.py  # 重算 data/prompt_embs（需 CV3-Eval 音频，一次性）
│   ├── score_wer.sh / run_asr.py / build_eval_list.py / average_wer.py
│   ├── eval_speaker_similarity.py # SIM（--prompt_embs 读缓存，--prompt_wavs 在线算）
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

质量评测使用原速，固定 `--seed 42 --timesteps 10 --cfg 2.0 --threads 3 --backend cpu --disable-time-stretch`，通过 `OMP_NUM_THREADS=3 taskset e0` 绑定 CPU5～7。串行与并行入口共用 [eval_config.sh](scripts/eval_config.sh)。输出为 44.1 kHz，SIM 和 DNSMOS 在评分时分别重采样到 16 kHz。

### 2. 批量合成并取回音频

先确认上一轮已停止且音频已取回。`push` 会替换设备上的参考特征、清单和运行脚本。对照实验可在这一步前改用其他允许的影子配置，并按该配置复验 L4。

从仓库根目录进入 `eval/`，后续命令在同一 Bash 会话执行。

```bash
cd eval && source .venv/bin/activate
export EVAL_LANG=hard_zh MODEL=voxcpm1.5-0.5b-cfg-qat-P-full-fsq_mat19_gptq149_a12.gguf
export DIT_QC=cpu_q4 DIT_QC_SCOPE=mlp DIT_QC_LAYERS= PREFILL_QC=off LM_QC=off TIMESTEPS=10
export RESULTS_ROOT="$PWD/results/${MODEL%.gguf}/${DIT_QC}-${DIT_QC_SCOPE}-${PREFILL_QC}-${LM_QC}-$(date +%Y%m%d-%H%M%S)"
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

多卡 ASR 可加 `--asr-njobs N`。每个子集的 `wav_res_ref_text.wer`、`spk_simi_scores.txt`、`mos.csv` 和 `dnsmos_mean.txt` 位于 `$RESULTS_ROOT/zero_shot/$EVAL_LANG/`。比较结果时一并保留构建版本、对应的 L4 日志和本轮 `run_eval.sh`。相同模型名和启动参数在[CFG 单分支 DiT 精度保护](../docs/shadow-weights.md#cfg-单分支-dit-的精度保护)生效前后可能对应不同的实际精度。

## 重新生成参考特征

仓库已包含四个子集的特征。需要复现时，在仓库根目录启动 Bash，设置 `CV3_EVAL` 指向含原始 `data/zero_shot/<lang>/waveform/` 的目录。使用 [导出环境](../model-export/README.md) 和原仓 AudioVAE。

```bash
set -euo pipefail
cd model-export
source .venv/bin/activate
export CV3_EVAL=/data/code2610/CV3-Eval
python -m tools.extract_prompt_feat --self-check
tmp=$(mktemp -d)
for lang in zh en hard_zh hard_en; do
  python -m tools.extract_prompt_feat --data-dir ../eval/data/zero_shot --lang "$lang" --out-dir "$tmp/$lang"
  cmp "$tmp/$lang/eval_manifest.tsv" "../eval/data/manifests/$lang.tsv"
  cp "$tmp/$lang/prompt_feats/"*.npz "../eval/data/prompt_feats/$lang/"
done
```

SIM 使用独立的 ERes2Net 说话人嵌入。若更换参考音频，在 `eval/` 激活其环境后运行 `python scripts/precompute_prompt_embs.py --cv3-root "$CV3_EVAL" --lang "$lang"`，逐个子集更新。

2026-12-22 用 [共用 WAV 读取函数](scripts/speaker_audio.py) 对应的 torchaudio 重采样流程重算四份 SIM 缓存，共 1,124 条。新旧参考嵌入的最低余弦相似度为 0.99999860。此值只反映参考变化，比较历史 SIM 时应对同一批合成音频重新评分。

## 并行任务恢复

`run_full_eval.sh` 与串行脚本共用模型精度保护和 P0 参数校验。已有 `parallel.campaign` 的任务须与当前配置一致。旧任务若没有标记，请先核实模型、构建和生成参数，再用原来的 `RUNNERS`、`RESULTS_ROOT` 并指定 `EVAL_LANGS=zh LEGACY_PARALLEL_LANG=zh` 运行。将两处 `zh` 替换为实际子集。脚本只接收所有分片已完成、数量正确且逐片清单匹配的旧结果。

## 困难集逐条核查

在 SM6650 上分别运行 `hard_zh` 和 `hard_en`，使用同一独立的 `RESULTS_ROOT`。每组按上文推送、启动，切换子集前先取回结果，再用 `FRESH=1` 启动下一组。Android 16 跨 adb 会话可能看不到 runner 进程，可用 `ANDROID_SERIAL` 固定设备。每次启动后运行以下命令，按 WAV 数和日志大小判断进展，连续 12 分钟无变化会报错。中断时用 `stop` 请求退出并恢复 walt。

```bash
bash scripts/device_eval.sh wait
bash scripts/device_eval.sh pull
```

两组完成并恢复 walt 后，在 `eval/` 中执行以下命令。报告适用于固定 seed 42、44.1 kHz 原速音频，读取等待时保存的两份子集日志。条数不符或有待核查项时返回非零。删除、插入标记只用于筛选待听审样本。

```bash
source .venv/bin/activate
bash eval_all.sh --decode-root "$RESULTS_ROOT/zero_shot" --langs 'hard_zh hard_en'
python scripts/hard_report.py "$RESULTS_ROOT"
```
