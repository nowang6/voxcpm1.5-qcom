# VoxCPM1.5 迁移说明

本项目原先以 VoxCPM-0.5B 为目标：原仓 `~/code/VoxCPM-0.5B`，输出 16 kHz，每轮生成 2 个 latent 帧。
2026-12-18 起文档改为 VoxCPM1.5：原仓换成 `~/code/voxcpm1.5-0.5b`，权重换成 `/data/models/VoxCPM1.5`，输出 44.1 kHz，每轮生成 4 个 latent 帧。

**迁移进度（2026-12-20）**：§3.5 cfg-distill、§3.1 model-export、§3.2 quantization 的代码已迁移；model-export 六腿对拍 `1e-6` 通过，`assets/mock/` 已重录，蒸馏产物 `models/voxcpm1.5-0.5b-distill-unified-{fp16,q4_0}.gguf`（583 张量）已导出并量化，L0 通过，L1 有 13/15 项通过，`lm_hidden` 和 `seam_fsq` 超差。主机 L2 已能运行，按原门槛未通过。见 [L1 超差分析](precision-voxcpm15-20261220.md#5-原量化版超差复验)。§3.3 的对拍工具已适配，合成链路和 §3.4 评测尚未完成。

## 1. 两版差异

以下数值取自两份 `config.json`、权重文件头和原仓源码。

| 项目 | VoxCPM-0.5B（旧） | VoxCPM1.5（新） |
|---|---|---|
| 原仓 | `~/code/VoxCPM-0.5B`：官方仓加本地蒸馏改动，含训练、时间戳、ZipEnhancer | `~/code/voxcpm1.5-0.5b`：官方仓 `300e4260` 的推理精简版，只含 `core.py`、`model/` 和 `modules/` |
| 主权重 | `pytorch_model.bin`（`state_dict` 包装） | `model.safetensors`（BF16，467 张量，无包装） |
| AudioVAE 权重 | `audiovae.pth`，`metadata.kwargs.sample_rate=16000` | 同名文件，`sample_rate=44100` |
| 采样率、hop、帧率 | 16 kHz，640 采样/帧，25 Hz | 44.1 kHz，1764 采样/帧，25 Hz |
| patch_size | 2（80 ms/轮，LM 12.5 Hz） | 4（160 ms/轮，LM 6.25 Hz） |
| ResidualLM 层数 | 6 | 8 |
| FeatEncoder 层数 | 4 | 8 |
| DiT 层数 | 4 | 8 |
| AudioVAE 解码器 | `decoder_dim` 1536，rates 8、8、5、2 | `decoder_dim` 2048，rates 7、7、6、3、2 |
| `max_length` | 4096 | 8192 |
| BaseLM、FSQ、RoPE | 24 层、hidden 1024、16/2 头、词表 73448 | 完全相同 |
| 分词器 | `tokenizer.json` 等 | 与旧版逐字节相同 |
| CFG 蒸馏 DiT | `voxcpm1-0.5b-cfg-distill` 140k 在役 | cfg-distill 代码已按 1.5 迁移，首个学生 `k12_single_v1`（K12 教材 TTS 数据）已训出，待评测。旧学生是 4 层、patch 2，与 1.5 结构不兼容 |
| 提示音频处理 | ZipEnhancer 降噪，torchaudio 重采样，可选文本规整 | soundfile 读取，soxr 重采样，不降噪、不规整 |
| 原仓与 model-export 环境 | torch 2.10.0+cu128，transformers 5.17.0 | torch 2.15.0+cu132，transformers 5.27.1（原仓 `uv.lock`） |

每轮 AR 生成的音频从 80 ms 变为 160 ms，相同 RTF 下每轮的计算预算随之翻倍，但 DiT、FeatEncoder 和 ResidualLM 的规模也同时变大，须重新测 RTF。

## 2. 产物契约

按 `model.safetensors` 头和 `audiovae.pth` 统计，导出命名规则不变。

| 模块 | GGUF 前缀 | 来源 | FP32 张量 | GGUF 张量 |
|---|---|---|---:|---:|
| BaseLM、FSQ、stop | `base_lm.` `fsq_layer.` `stop_proj.` `stop_head.` | `model.safetensors` | 225 | 225 |
| ResidualLM 与两个 DiT 投影 | `residual_lm.` `lm_to_dit_proj.` `res_to_dit_proj.` | `model.safetensors` | 77 | 77 |
| FeatEncoder 与到 LM 的投影 | `feat_encoder.` `enc_to_lm_proj.` | `model.safetensors` | 78 | 78 |
| DiT | `dit.` | `feat_decoder.estimator.*` | 87 | 87 |
| AudioVAE 解码器 | `audio_vae.decoder.` | `audiovae.pth` 的 `decoder.*` | 150 | 112 |
| 合计 | | | 617 | 579 |

- AudioVAE 解码器有 38 对 weight_norm（旧版 31 对），GGUF 导出时合并为 `weight`，Snake alpha 仍由 `[1,C,1]` 变为 `[C,1]`。
- DiT 每层 4 个注意力矩阵、3 个 SwiGLU 矩阵和 2 个归一化，顶层 7 个矩阵、8 个偏置或归一化，合计 63 个二维、24 个一维张量。官方版没有 `dit.cfg_mlp.*`，`voxcpm_dit_config_use_distill` 为假。
- FP16 张量数据约 1611 MiB（LM 栈 1529 MiB，解码器 82 MiB），不含 GGUF 元数据。官方版未生成 GGUF。蒸馏版量化后大小与精度分布见[架构文档](architecture.md#21-官方版与蒸馏版)。
- 新产物命名为 `models/voxcpm1.5-0.5b-distill-unified-fp16.gguf` 和 `models/voxcpm1.5-0.5b-distill-unified-q4_0.gguf`。分词器产物仍为 `models/voxcpm-tokenizer.gguf`，内容不变，但须从新权重目录导出以保持同源。

## 3. 代码改动清单

### 3.1 model-export

**已完成（2026-12-20）**：`tools.verify` 六腿 max|Δ| 全为 0，`tools.verify_distill` 两腿 max|Δ| 为 0，`pytest tests/` 53 项通过。录制夹具文本追加了一句使 `num_frames` 达到 128（≥100，QA §6.4 Guard 门槛），`prefill.npz` 同机重录逐位一致。

| 文件 | 改动 |
|---|---|
| `tools/common.py` | `VOXCPM_REPO` 默认改为 `~/code/voxcpm1.5-0.5b`；`AUDIOVAE_PTH`、`ORIG_CONFIG_JSON` 改到 `/data/models/VoxCPM1.5`，主权重改为 `model.safetensors`，每个 patch 的采样点数由模型配置决定 |
| `tools/export_weights.py` | 用 `safetensors.load_file` 读主权重；`EXPECTED_TOTAL` 改为 617；`--dit-weights` 接入 1.5 学生的 91 个张量并校验默认检查点摘要 |
| `tools/export_gguf.py` | 默认文件名和 `general.name`；元数据写入 patch 4、各 8 层、44100 Hz、hop 1764 和新的 rates |
| `vae/config.py` `dit/config.py` `feat/config.py` `lm/config.py` | 默认值改为 1.5：层数 8、patch 4、`max_length` 8192、`decoder_dim` 2048、rates 与采样率 |
| `main.py` `tools/record_mock.py` | 改用新仓接口：`VoxCPM(路径, optimize=False)`，`from_pretrained` 不再接受 `load_denoiser`，`generate_streaming` 不再接受 `normalize`、`denoise`；`patch_len_samples = 4 × chunk_size`；重新录制整个 `assets/mock/` |
| `tools/extract_prompt_feat.py` | 去掉 ZipEnhancer，按新仓用 soxr 重采样到 44.1 kHz；`PATCH_SIZE` 7056；输出 `[T_a,4,64]` |
| `tools/export_tokenizer_gguf.py` | `DEFAULT_MODEL_DIR` 改到 `/data/models/VoxCPM1.5` |
| `tools/verify.py` `tools/replay_mock.py` `tests/` | 层数、形状和总张量数断言改为 1.5；`tools.verify_distill`、`tools.record_distill_dit` 和 `dit_distill.npz` 已切换至 1.5 的 128 帧参考 |
| `pyproject.toml` `uv.lock` | torch、transformers 版本与原仓 `uv.lock` 一致，否则 `1e-6` 对拍失去意义 |

`load_orig_*_module` 按文件路径加载原仓的 `audio_vae.py`、`minicpm4/`、`local_dit.py`、`local_encoder.py`，新仓这些文件的相对路径和导入未变，加载方式可以保留。

### 3.2 quantization

**已完成量化，未通过验收**。蒸馏产物 583 张量（16 Q4_0、313 Q8_0、254 F16）。L0 通过，L1 有 13/15 项通过，`lm_hidden` 和 `seam_fsq` 超差。主机 L2 已能运行，按原门槛未通过。见 [L1 超差分析](precision-voxcpm15-20261220.md#5-原量化版超差复验)。

- `quantize.cpp` 的 DiT 规则按层号匹配：第 0 层以外所有 SwiGLU 矩阵转 Q8_0。8 层时命中第 1～7 层共 21 个矩阵，旧版是 9 个。D4 的离群值依据来自 4 层 DiT，新分布须按[门槛变更规则](quantization-qa.md#65-门槛变更规则)重新校准，不能直接沿用。
- AudioVAE 规则按名字匹配：转置卷积 `decoder.model.{N}.block.1.weight` 在 1.5 中位于 model.2～6（旧版 2～5），折叠后行宽为 `2r×Cout`；残差块的 k=1 卷积仍可折叠成整除 32 的行宽。按现行规则推算，解码器为 16 个 Q4_0、5 个 Q8_0、其余 F16，以实际运行 `--dry-run` 为准。
- `run_qa.sh` 和 `validate_*.py`：默认使用蒸馏产物，已按 T=141 的录制执行 15 项主验收。保留原 L1 和 L2 门槛，变更须有独立依据。

### 3.3 inference

| 位置 | 改动 |
|---|---|
| `tts/tts_cli.h`、设备及 Guard 脚本 | 部署目标为 `voxcpm1.5-0.5b-distill-unified-q4_0.gguf`。根脚本和推理 e2e 已更新，合成及其余脚本随 VAE 迁移 |
| `tools/prefill_forward.cpp`、`src/prefill.cpp` | 已从 GGUF 读取 patch_size，校验 `feat [T,4,64]`，同步更新文本段检查、建图、拷贝长度及断言。主机 T=141 已跑通，数值未过 |
| `tools/dit_replay.cpp` | 已从 mu 读取帧数，按 GGUF 校验 `cond/x0/latent_ref [N,64,4]`，同步更新输入图、转置索引和缓冲大小。当前 N=128 |
| `tts/tts_engine.cpp` | `sample_rate` 和 `patch_len_samples` 的默认值 16000、1280 改为 44100、7056；`patch_size` 已从元数据读取，预热图 `2 × patch_size` 随之变为 8 帧，`--vae-decode-every 3` 每次解码 12 帧。须一并替换稳态图、滑动窗口、尾块和取样索引中的固定两帧假设 |
| `src/audio-vae.cpp` | 结构由元数据 `decoder_rates` 驱动，但 5 级上采样、`decoder_dim` 2048 和新的卷积核宽度须重新核对权重加载、重排缓冲和流式状态站点数（旧版 17 处） |
| `src/unified-cfm.cpp` | 单请求序列从 1 + 2 + 2 变为 1 + 4 + 4 = 9 列；官方 DiT 走有条件、无条件双分支，batch 为 18 行；时间条件表和 RoPE 位置按 patch 4 复核 |
| `src/dit-matmul.cpp` `src/dit-matmul-split.cpp` | 五列内核固定 `ne[1] == 5`，1.5 不会命中。须决定扩展为 9 列还是先回退 ggml |
| `src/dit-qc.h` | 精度保护只对 `use_distill` 生效。官方 DiT 在默认 `VOXCPM_DIT_QC=cpu_q4 + mlp` 下会把 8 层全部 24 个 MLP 矩阵降为 Q4_0，这种降精度在 1.0 上已被实测否决（D4、QA §4.2）。适配时先把 DiT 影子默认改为 `off`，或把保护逻辑扩展到官方模型 |
| KV 容量 | `max_length` 8192 使静态 KV 上限翻倍，引擎仍按前缀和生成上限收缩 |
| `tts/streaming_timestretch.cpp` | Sonic 需支持 44.1 kHz，变速后时长口径不变 |

### 3.4 eval

- `data/prompt_feats/` 须用 1.5 的 AudioVAE 重新提取为 `[T_a,4,64]`，旧缓存不可用。
- `scripts/device_eval.sh`、`run_full_eval.sh` 的默认 `MODEL`。
- 输出为 44.1 kHz，ASR、SIM、DNSMOS 的模型都是 16 kHz 输入。评分前核对各脚本是否自行重采样。

### 3.5 cfg-distill

**代码迁移已完成（2026-12-19），冒烟通过，首个学生权重 `k12_single_v1` 已用 K12 教材 TTS 数据训出（验证 loss 0.0226，待 ASR 评测）。** 现有 vendored 代码只改配置默认值（8 层、patch 4、`max_length` 8192、AudioVAE 1.5 参数）和脚本里的路径、采样率、形状，蒸馏补丁（`cfg_mlp`、`compute_cfg_distill_loss`、`distill_solver`、`compute_dit_conditions`）与 DiT 代码原样保留——它们与原仓只差蒸馏补丁，数学不随模型规模变化。预计算新增输入采样率硬校验，`prepare_tts_data.py` 新增 `--subset_manifest` 子集模式，`build_k12_manifest.py` 从 K12 TTS 输出生成清单。依赖版本对齐原仓 `uv.lock`（torch 2.15.0、transformers 5.27.1），去掉 torchaudio 改用 soxr。

旧的 140k 学生权重（4 层、patch 2）和 `/data/datasets/cfg-distill/train*` 的 v2 LMDB（`x1`、`cond` 为 `(64,2)`）只对应 VoxCPM-0.5B，不能复用。1.5 的数据、LMDB 与产物路径：`/data/datasets/cfg-distill/voxcpm1.5/{processed-*,lmdb-v2-*}`、`/data/models/voxcpm1.5-0.5b-distill/`。约束（教师冻结、`cfg_mlp` 零初始化、`distill_use_dt=False`、`t_sampling uniform`、`cfg_lr_mult 10`、`cfg_value` = 训练 `w`）不变；首步 loss 基准、吞吐与数据配方见 [cfg-distill/README](../cfg-distill/README.md)。

**下游蒸馏路径的导出与量化已完成（2026-12-20）**，inference 侧的回放已适配，影子配置待复验。1.5 蒸馏版张量数：FP32 621、GGUF 583（官方 579），与预期一致。

| 位置 | 状态 |
|---|---|
| `model-export/tools/common.py` `DISTILL_DIT_SAFETENSORS` | 已指向 `/data/models/voxcpm1.5-0.5b-distill/k12_single_v1/final/model.safetensors`（原计划路径不存在） |
| `model-export/tools/export_weights.py` | 已改：`EXPECTED_TOTAL` 617、`DISTILL_DIT_TOTAL` 91 |
| `model-export/tools/export_gguf.py` | 已改：`EXPECTED_TOTAL` 579，默认名 `voxcpm1.5-0.5b-distill-unified-*`（需传 `--weights-dir ../assets/weights-distill`） |
| `model-export/tools/verify_distill.py` `record_distill_dit.py` | 已改：91 键，`[N,64,4]`（N=128），`verify_distill` 与 `record_distill_dit --gguf` 均 max\|Δ\|=0 |
| `inference/tools/dit_replay.cpp` | 已支持按模型和夹具读取 patch 与帧数，结果见 [L1 超差分析](precision-voxcpm15-20261220.md#5-原量化版超差复验) |
| `inference/src/dit-qc.h` `dit_q8_mlp_slots` | **待复验**：现有遍历逻辑对 1.5 学生会选第 1～7 层 21 个 Q8_0，须按 D4 重校准 |
| `quantization/validate_prefill_q4_0.py` `validate_block_level.py` | 已改：基数 579，蒸馏版 583 |

## 4. 重新验收

1. model-export：`python -m tools.verify` 六腿对拍通过，阈值 `1e-6`，两侧 torch 版本一致。**已通过（2026-12-20，六腿 max|Δ| 均为 0；torch 2.15.0+cu132 两侧一致）。**
2. 重新录制 `assets/mock/`，重跑 `run_qa.sh` 的 L0、L1、L2 和主机 L4 Guard。门槛按 QA §6.5 校准，记录参考幅值、误差分布和校准依据。**夹具已重录（T=141，128 帧）；L0 通过，L1 有 13/15 项通过，`lm_hidden` 和 `seam_fsq` 超差。主机 L2 已能运行，按原门槛未通过。见 [L1 超差分析](precision-voxcpm15-20261220.md#5-原量化版超差复验)。L4 待迁移。**
3. 设备 L2 → 设备 L4（DiT 影子先 `off`）→ 核对影子派生日志 → 再逐项开启影子并复验 L4 → 重测 RTF 基线。**待 inference 迁移。**
4. 重提提示特征后跑完整评测，替换[历史基线](../eval/README.md#历史基线sm6650-实测2026-10产物已下线仅作质量记录)。**待 eval 迁移；`extract_prompt_feat.py` 已按 1.5 改造并自检通过，本机 `assets/out/zero_shot_prompt_feat.npz` 已重提为 `[22,4,64]`，与录制 BF16 逐位一致。**
5. cfg-distill：首步 loss 与 README 记录的 1.5 基准相差不超过 ±10%，训练跑满计划步数且无 `DIVERGED`；选定检查点后 CV3 评测对比教师，再按上表接下游导出与 L4。**训练已完成；下游导出与量化已完成（以 `final` 为默认检查点）；CV3/ASR 评测与 L4 待做。**

旧模型的验收快照、门槛表和 RTF 记录保留在各文档中，作为校准依据和对照，不删除。

## 5. 待决策

| 事项 | 说明 |
|---|---|
| DiT 离线量化范围 | 第 1～7 层 SwiGLU 全部 Q8_0，还是只取部分层。2026-12-20 的蒸馏候选按"全部 21 个"量化（规则沿用），L0/L1 不覆盖 DiT 数值，须待 inference L4 与蒸馏开环回放后定论 |
| DiT 影子默认值 | 官方模型下降精度风险已在 1.0 实测，需先定默认 `off` 再实验 |
| 五列内核 | 扩展为 9 列内核，或维持 ggml 回退 |
| CFG 蒸馏 | 已决定重训（2026-12-19）：代码迁移完成，训练数据改为 K12 教材 TTS 音频（`k12_tts_out`，161.7 小时，单一音色），五库通用语料作备选配方（16 kHz 原生语料占 79% 的带宽风险待评估）。重训后每步只算一路，序列仍为 9 列 |
| 提示音频前处理 | 原仓 1.5 不降噪、不规整。录制和对拍须与原仓一致 |
