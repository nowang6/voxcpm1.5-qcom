# VoxCPM1.5-QNN 架构与设计决策

VoxCPM1.5 在 Linux x86_64 主机上导出、量化和验证，在高通 ARM64 设备上用三个 CPU 核合成语音。
VoxCPM1.5 官方 DiT 通过有条件、无条件两路计算 CFG。[蒸馏](../cfg-distill/README.md)学生 `k12_single_v1` 只算一路，已导出并量化，L0 通过，L1 与主机 L2 未通过，详见[量化验收快照](../quantization/README.md#验收快照)。
唯一合成入口 `tts-bin` 接收目标文本、参考音色特征和转写，输出 44.1 kHz PCM16 WAV。

**合成链路已按 VoxCPM1.5 迁移（2026-12-20），评测仍待迁移。** 主机 ctest 10 项通过；FP16 与 `dit_fsq_lm10` 候选通过主机和 QCS8550 的 L4，默认 `q4_0` 的 frame0 mu cos 为 0.9989 未达 0.999；QCS8550 三核在役影子下 RTF 中位数 2.287（默认 `q4_0` 未通过 L4，仅作性能记录），**未达实时**，见[1.5 复测记录](#74-qcs8550-复测记录voxcpm15-2026-12-20)。本文的层数、张量数和生成流程按 VoxCPM1.5 的配置与权重描述；标注"VoxCPM-0.5B"的表格、门槛和实测记录是旧模型的校准依据，替换前继续有效。

- 修改模型或量化策略时，先核对[产物契约](#2-产物契约)和[验收范围](#5-验证与误差归因)。
- 修改推理代码时，先看[生成流程](#3-一次合成如何执行)和[运行时约束](#6-推理运行时)。
- 调整运行时精度时，先看[影子权重的作用范围和派生日志](shadow-weights.md)。
- 上板前检查[部署与基准](#7-部署与基准)。历史取舍和实测依据见[决策记录](#8-设计决策记录)。

## 1. 系统边界

```text
主机
  官方权重（可替换为同版本的蒸馏 DiT）→ model-export → FP16 GGUF → quantization → 混合精度 GGUF
  tokenizer.json → model-export → 分词器 GGUF
  参考音频 → 重采样 → AudioVAE encoder → zero_shot_prompt_feat.npz（原仓不降噪）
  原仓真实推理 → assets/mock/ → 量化验收与推理对拍

设备
  混合精度 GGUF → WeightStore 原权重 → 按阶段派生影子权重
  原权重与影子权重 + 分词器 GGUF + 参考特征与转写 + 目标文本 → tts-bin → WAV
```

[导出](../model-export/README.md)、[量化](../quantization/README.md)和[推理](../inference/README.md)独立构建、互不链接。
三者通过 GGUF 交换模型和分词器，通过 `assets/mock/` 共享对拍数据。
量化使用 ggml 0.9.7，推理使用 ggml 0.22.0。两份源码禁止互换或单向同步，Q4_0 和 Q8_0 核心算法须逐字节一致（D2）。

[蒸馏](../cfg-distill/README.md)已面向 VoxCPM1.5 重训学生 DiT（首个权重待评测），目前可部署的学生权重仍只有 VoxCPM-0.5B 版。[评测](../eval/README.md)在主机上用 `eval_all.sh` 对设备输出计算 CER/WER、SIM 和 DNSMOS。
两者都不参与设备上的推理循环。

## 2. 产物契约

### 2.1 官方版与蒸馏版

[权重导出器](../model-export/tools/export_weights.py)将各模块统一命名并保存为 FP32。
[GGUF 导出器](../model-export/tools/export_gguf.py)合并 AudioVAE 的 weight_norm 参数（VoxCPM1.5 为 38 对，VoxCPM-0.5B 为 31 对），检查 FP16 数值有限性，写盘后逐字节读回校验。
量化保持张量总数不变。VoxCPM1.5 蒸馏版一行取自 2026-12-20 的导出与 `--dry-run` 实测（L0 通过，L1 与主机 L2 未过，见[量化验收快照](../quantization/README.md)）；VoxCPM-0.5B 两行取自历史快照。

| 版本 | FP32 张量 | GGUF 张量 | Q4_0 / Q8_0 / F16 张量数 | 权重大小（FP16 → 量化） |
|---|---:|---:|---:|---:|
| VoxCPM1.5 蒸馏版（k12_single_v1，部署目标） | 621 | 583 | 16 / 313 / 254 | 1615.00 → 890.95 MiB |
| VoxCPM1.5 官方版 | 617 | 579 | 16 / 313 / 250（推算，未生成） | 约 1611 MiB → 约 887 MiB |
| VoxCPM-0.5B 蒸馏版（旧在役） | 503 | 472 | 13 / 258 / 201 | 1299.46 → 715.74 MiB |
| VoxCPM-0.5B 官方版 | 499 | 468 | 13 / 258 / 197 | 1295.46 → 711.73 MiB |

VoxCPM1.5 的目标产物为 `models/voxcpm1.5-0.5b-distill-unified-q4_0.gguf`，校验时使用同源的 `-fp16.gguf`。旧在役文件为 `models/voxcpm1-0.5b-distill-unified-q4_0.gguf`。
两版蒸馏版都替换 `dit.*` 并新增四个 `dit.cfg_mlp.*` 张量，其余张量与各自官方版相同（VoxCPM1.5 官方版只导出 FP32 统一权重供 `tools.verify` 对拍，未生成 GGUF）。
[DiT 加载器](../inference/src/unified-cfm.cpp)要求 `voxcpm_dit_config_use_distill` 为真时四个张量齐全，为假时全部缺省。VoxCPM1.5 蒸馏版该值为真，官方版为假。

### 2.2 模型布局

模型的 `general.architecture` 为 `voxcpm-unified`。配置键按 `voxcpm_{audio_vae|dit|lm|enc}_config_<field>` 展平，包含 hop length、head dimension 和 RoPE 参数。
LongRoPE 的 cos/sin 表由运行时重建。下表为 VoxCPM1.5，BaseLM、FSQ 和分词器与 VoxCPM-0.5B 完全相同。

| 模块 | GGUF 前缀 | 张量数 | 结构与布局 |
|---|---|---:|---|
| BaseLM | `base_lm.`、`fsq_layer.`、`stop_proj.`、`stop_head.` | 225 | 24 层，hidden 1024，16 个查询头、2 个 KV 头，词表嵌入为 `[73448,1024]` |
| ResidualLM | `residual_lm.`、`lm_to_dit_proj.`、`res_to_dit_proj.` | 77 | 8 层（旧版 6 层、59 个张量），两个投影将两路隐藏状态映射到 DiT 条件 |
| FeatEncoder | `feat_encoder.`、`enc_to_lm_proj.` | 78 | 8 层非因果编码器（旧版 4 层、42 个张量），保留 `special_token [1,1,1,1024]`，取 CLS 位置输出 |
| DiT | `dit.` | 87 | 8 层非因果网络（旧版官方 51、蒸馏 55），输入包含时间条件、mu、cond 和带噪特征 |
| AudioVAE | `audio_vae.decoder.` | 112 | 仅解码器，上采样倍率依次为 7、7、6、3、2（旧版 8、8、5、2），Snake alpha 从 `[1,C,1]` 变为 `[C,1]` |

### 2.3 分词器与音色

- `models/voxcpm-tokenizer.gguf` 只含 `tokenizer.ggml.*` 元数据。分词器文件与 VoxCPM-0.5B 逐字节相同，但须从 `/data/models/VoxCPM1.5` 导出以保持同源。[导出时](../model-export/tools/export_tokenizer_gguf.py)用 `--verify` 检查分词 ID 与 `prefill.npz` 的 `text_token` 逐位相同。
- 端侧没有 AudioVAE 编码器。主机[预先提取参考特征](../inference/README.md#生成参考音色特征)，部署时同步 `zero_shot_prompt_feat.npz` 和 `zero_shot_prompt.txt`。
  原仓把参考音频用 soxr 重采样到 44.1 kHz 后编码，不降噪。NPZ 中的 `prompt_feat` 形状为 `[T_a,4,64]`，至少需要两个 patch 供流式解码预热。VoxCPM-0.5B 的 NPZ 为 16 kHz、`[T_a,2,64]`，不可沿用。

## 3. 一次合成如何执行

[`tts.cpp`](../inference/tts.cpp)解析参数、应用影子权重默认值并初始化播放接口。
[`TtsEngine`](../inference/tts/tts_engine.cpp)负责从加载到写盘的完整流程。每轮自回归（AR）生成一个 patch，含 4 个 latent 帧。
每帧对应 1764 个采样点，所以每轮产生 7056 个采样点，即 44.1 kHz 原速 160 ms 音频。VoxCPM-0.5B 为每轮 2 帧、640 采样、80 ms。

### 3.1 Prefill 初始化双 KV

1. 将参考转写和目标文本拼接后分词，中文按单字拆分，不加 BOS，末尾追加 `audio_start`。目标文本单独计数，用于限制生成长度。
2. 将文本段和参考音频段拼成长度为 `T` 的序列，用互补掩码选择词嵌入和 FeatEncoder 批量计算的音频嵌入。
3. [PrefillModel](../inference/src/prefill.cpp) 复用 FeatEncoder、BaseLM 和 ResidualLM，一次因果前向写入两套 KV cache。文本位置保留 BaseLM 原始输出，音频位置将 FSQ 输出与音频嵌入相加，再送入 ResidualLM。
4. 两路末位隐藏状态分别投影后相加得到首帧 `mu`。参考音频最后一个 patch 提供首帧 `cond`。

生成上限取目标 token 数 × 6 + 10、`--max-len` 和剩余 KV 容量的最小值。
正数 `--max-frames` 可进一步截断。引擎在分配双 KV 前按前缀长度和生成上限收缩容量。当前只支持一次完整 prefill。

### 3.2 AR 循环与停止条件

```text
mu、cond、噪声 x0 → DiT → 当前 patch → 流式 AudioVAE → 变速 → WAV

继续生成时
  当前 patch → FeatEncoder → curr_embed → BaseLM → FSQ
  curr_embed + FSQ 输出 → ResidualLM → 与 FSQ 输出分别投影并拼接 → 下一轮 mu
  当前 patch → 下一轮 cond
```

1. **生成 patch**。[UnifiedCFM](../inference/src/unified-cfm.cpp)执行 10 步 Euler 求解。VoxCPM1.5 官方版采用有条件和无条件两个分支合成 batch 计算 CFG，每步为 2 × 9 行（1 个条件向量、4 个前缀位置、4 个带噪位置）。VoxCPM1.5 蒸馏版每步只算一路 9 行，`cfg_mlp` 将训练时的 `w` 编入时间条件，推理保持 `cfg_value = w = 2.0`、dt 嵌入输入为零。
2. **提交音频并判断停止**。当前 patch 先进入 VAE 队列。当 `i > min_len` 且上一轮 BaseLM 的 `stop_proj → SiLU → stop_head` 预测停止时，保留当前 patch，排空尾部队列并结束。
3. **更新隐藏状态**。FeatEncoder 将当前 patch 编成 `curr_embed`。BaseLM 更新 KV 并预测下一次停止标志。FSQ 将隐藏维度从 1024 投影到 256，执行 `round(tanh(x) × 9) / 9`，再投影回 1024。
4. **准备下一轮**。ResidualLM 接收 `FSQ 输出 + curr_embed`，与 BaseLM 一样写入位置 `T + i`。下一轮的 `mu` 投影已并入 ResidualLM 单步图。

## 4. 离线量化

文件名中的 `q4_0` 表示基础策略。**磁盘上大部分矩阵使用 Q8_0，设备还会按计算阶段派生影子权重**。
两者分别决定文件内容和实际计算精度。

[`quantize.cpp`](../quantization/quantize.cpp)先由 `choose_target_type` 确定各张量类型，再用 `std::thread` 按行块并行调用 `ggml_quantize_chunk`，逐块检查数值后统一写盘。构建须指定 `-DGGML_OPENMP=OFF`。

| 权重 | 在役 GGUF 类型 | 依据 |
|---|---|---|
| stop 头、偏置、归一化参数、alpha、特殊 token、深度卷积核 | F16 | 保留小张量和敏感参数 |
| DiT 第 0 层以外的 SwiGLU 矩阵 | Q8_0 | 第 0 层存在激活离群值，其他 DiT 权重保留 F16（D4）。VoxCPM-0.5B 为第 1～3 层 9 个矩阵，VoxCPM1.5 按同一规则为第 1～7 层 21 个 |
| 词嵌入、双 LM、FeatEncoder、FSQ 和相关投影的其余矩阵 | Q8_0 | 限制误差进入深层网络和 FSQ（D3、D6） |
| AudioVAE 转置卷积核 | Q8_0 | 运行时重排成单次 GEMM 的权重（D5） |
| AudioVAE 可分块的普通卷积核 | Q4_0 | 折叠后行宽无法被 32 整除时保留 F16 |

ggml 沿行宽分块，直接使用卷积核宽度常常无法对齐。量化器把三维卷积核折叠成二维，保持扁平元素顺序不变。
运行时再按计算布局重排转置卷积权重。实验类型与完整优先级见[量化说明](../quantization/README.md)。

表中的依据来自 VoxCPM-0.5B 的实验。VoxCPM1.5 的 DiT 和解码器层数、卷积核宽度都已变化。2026-12-20 已用同一规则量化 1.5 蒸馏候选（DiT 第 1～7 层 21 个 SwiGLU 矩阵 Q8_0，解码器 16 Q4_0 / 5 Q8_0），L0 通过；L0/L1 不覆盖 DiT 与 VAE 的数值。合成链路迁移后的首句 L4 已跑通（FP16 mu cos 0.999750），但 D4 在 1.5 上的离线量化范围仍须用多语句 L4 和蒸馏开环回放重新校准，不能直接沿用旧结论。

## 5. 验证与误差归因

先固定实现和输入，再改变权重精度。导出阶段用 `python -m tools.verify` 对照原仓的五个模块和 prefill，
蒸馏版另用 `python -m tools.verify_distill` 检查估计器单步和 10 步轨迹。两者均使用同权重、同输入、CPU FP32，阈值为 `1e-6`。
VoxCPM1.5 已重录 `assets/mock/`。如需修改 L1 和 L2 门槛，须按[量化 QA](quantization-qa.md#65-门槛变更规则)重新校准。

| 层级 | 要回答的问题 | 工具与判据 |
|---|---|---|
| L0 | 文件是否正确量化？ | [run_qa.sh](../quantization/run_qa.sh)检查类型分布、反量化误差上界及 F16 字节一致性 |
| L1 | 权重精度变化对模型有多大影响？ | 同一脚本先做 FP16 自对照，**只以真实录制的 `prefill.npz` 为主验收依据**。单步用于定位，随机压力输入只做结构断言和诊断 |
| L2 | C++ prefill 能否正确接入首步？ | [voxcpm-prefill-forward](../inference/tools/prefill_forward.cpp)比较中间量、FSQ 格点、双 KV 和首步输出，退出码 0 表示通过 |
| L3 | 影子权重在目标 CPU 上有何收益？ | 同设备、绑核、输入和生成参数下做 A/B，核对实际派生记录，分别跑 L4 |
| L4 | 实际配置能否完成闭环生成？ | `tts-bin --timesteps 10 --x0-dir …/captures` 固定录制噪声，要求 cond0 校验通过、首帧 mu 余弦相似度 ≥ 0.999、stop 正常触发 |
| 蒸馏 DiT 专项 | 固定输入后，DiT 的误差集中在哪些帧？ | [voxcpm-dit-replay](../inference/tools/dit_replay.cpp) 逐帧对照同源 FP32 参考，记录误差分布。仅优化计算内核时，还须在同一设备验证优化前后的数值等价性 |

**覆盖边界**。L0 检查全文件，L1 主验收和 L2 只执行 prefill 及其与单步的衔接。
首帧 mu 是 DiT 的输入，无法单独证明 DiT 输出正确。改动 DiT 或 VAE 后还要检查 L4 的 latent、停止行为和音频。闭环误差会逐帧累积，整段波形相关性仅供参考。

[录制工具](../model-export/tools/record_mock.py)使用固定种子 `20260920` 记录原仓推理。L2 和 L4 必须同步原始 `assets/mock/` 整包。
当前夹具由 VoxCPM1.5 用 torch 2.15.0+cu132 录制，T=141，共 128 帧。

- `manifest.json` 记录文本、超参数、来源和帧数。`prefill.npz` 提供输入及参考中间量，`lm_init.npz` 保存双 KV 和末位状态，`lm_steps.npz` 用于单步回放。
- `captures/` 保存各帧的 mu、cond、x0、参考 latent 和解码窗口。`reference.wav` 提供波形参照。超过录制帧数后允许现场采样，录制范围内发生回退须检查缺帧。
- `dit_distill.npz` 保存 1.5 学生检查点的开环参考，含 128 帧。官方 L4 首帧 latent 的 0.996 门槛不适用于这份参考。QCS8550 和 SM6650 各自按[蒸馏 DiT 专项验收](quantization-qa.md#67-蒸馏-dit-专项验收)核对权重、回放结果和加速路径。

门槛表、校准依据和实验记录见[量化 QA](quantization-qa.md)。禁止根据候选结果倒调门槛（D9、D10）。

## 6. 推理运行时

### 6.1 内存归属与图生命周期

| 数据 | 持有者 | 生命周期 |
|---|---|---|
| GGUF 原始权重 | [VoxCPMWeightStore](../inference/src/weight-store.cpp) | 按文件类型加载到 CPU 权重缓冲区，模型共享 |
| KV、位置、掩码、派生常量 | 各模型独立的持久缓冲区 | 跨图保留，prefill 结束后仍可读取 |
| 影子权重 | 各模型独立的 REPACK 缓冲区 | 与原权重并存，prefill 结束即释放序列副本，单步和 DiT 副本继续保留 |
| 图输入和中间激活 | [VoxCPMBackend](../inference/src/backend.cpp) 的 gallocr arena | 按图复用，同一地址可被下一张图覆盖 |

**KV 禁止放入计算 arena**。prefill 图只执行一次，释放其计算内存后，AR 仍要读取双 KV。
DiT、FeatEncoder、BaseLM、ResidualLM 和 VAE 的静态图在循环外构建并预留空间。
循环内用 `tensor_set` 更新输入，紧接本图的 `compute`。尤其是共享 arena 的 BaseLM 和 ResidualLM，提前给下张图填入数据会被当前图覆盖。

开启 `VOXCPM_PROFILE_OPS=1` 后，后端改用按图缓存的 `ggml_backend_sched`，通过节点回调统计耗时。画像路径由 `alloc_graph` 完成切分和分配，避免重复切图。

### 6.2 KV 读写和执行顺序

[注意力实现](../inference/src/models/llama-graph.cpp)将位置作为运行时输入，使单步图在前缀增长时保持形状不变（D8）。

| 阶段 | 写入 | 注意力读取与顺序 |
|---|---|---|
| Prefill（`n_past == 0`） | 用 `ggml_cpy` 将旋转后的 K 和 V 分别写入持久槽位，把复制节点显式加入图，确保执行 | 直接读取本图产生的 K/V，无需等待缓存回读，跳过 `kv_sync` |
| AR 单步 | `ggml_set_rows` 按运行时位置写入两个缓存 | 读取写入结果的全长 view，天然依赖写入节点。前缀掩码屏蔽尚未写入的槽位 |

缓存须先清零。即使未写位置的注意力权重为零，与 NaN 或 Inf 相乘仍可能污染结果。
GQA 由 `flash_attn_ext` 直接处理不同的查询头和 KV 头数量，禁止手动复制 KV 头。

### 6.3 影子权重与 CPU 内核

[影子权重实现](../inference/src/seq-qc.cpp)为选中的矩阵分配同形副本，按需复制或重量化，写入 CPU REPACK 缓冲区供 I8MM 内核使用。
原始 GGUF 保持不变。无 I8MM 的 x86 主机跳过派生，主机对拍无法代替设备复验。

| 调用阶段 | `tts-bin` 默认配置 | 影响范围 |
|---|---|---|
| Prefill | `VOXCPM_PREFILL_QC=cpu_q8` | 序列前向使用 Q8_0 副本，L2 工具默认关闭此项 |
| LM 单步 | `VOXCPM_LM_QC=cpu_q4`，范围 `mlp` | 双 LM 的 MLP 使用 Q4_0 副本，与 prefill 分开选择 |
| DiT（VoxCPM-0.5B 蒸馏版） | `VOXCPM_DIT_QC=cpu_q4`，范围 `mlp` | 兼容旧参数，保留 GGUF 精度，仅重排第 1～3 层已有的 9 个 Q8_0 SwiGLU 矩阵 |
| DiT（VoxCPM1.5 蒸馏版） | `VOXCPM_DIT_QC=cpu_q4`，范围 `mlp` | 保持 44 个 F16 矩阵，只重排第 1～7 层的 21 个 Q8_0 SwiGLU 矩阵。QCS8550 已核对 `q8_copy=21`、转精度计数全 0。DiT 全 F16 的候选（`*-f16-q4_0`）无 Q8_0 可重排，关闭影子后无 DiT 派生日志，此时三个 QC 开关须全 `off` |
| DiT（VoxCPM1.5 官方版） | `off` | 精度保护只对蒸馏模型生效，`cpu_q4 + mlp` 会把 8 层的 24 个 MLP 矩阵降为 Q4_0，因此官方版关闭 DiT 影子 |

[DiT](../inference/src/unified-cfm.cpp)预计算时间条件表和 F32 常量。VoxCPM-0.5B 蒸馏版单请求每步的序列由 1 个条件向量、2 个前缀位置和 2 个带噪位置组成，共 5 列。
支持 FP16FML 的 ARM64 CPU 对这 5 列使用[五列矩阵乘法](../inference/src/dit-matmul.cpp)。VoxCPM1.5 的序列为 1 + 4 + 4 = 9 列，且官方 DiT 走双分支，内核不会命中，当前回退 ggml。
五列内核中，每个线程独占一段输出行，复用同一行的权重，F16 乘法、F32 累加，按原 ggml 的顺序归约。线程号与物理核一一绑定（ggml 线程池 `strict_cpu`）时，[行分配](../inference/src/dit-matmul-split.cpp)按各线程实测的每行耗时把连续行分给线程，其余情形均分；每行是独立点积，两种分配的输出逐位相同。输入转换节点和计算节点都在建图时创建，图运行期间无需另分配持久权重。量化矩阵、其他形状和不支持的 CPU 仍走 ggml。见[精度与耗时复验](quantization-qa.md#44-dit-五列矩阵乘法)。
做 A/B 时按[影子权重专题](shadow-weights.md)限制范围或层号，并核对日志中实际派生的类型和数量。

### 6.4 流式 AudioVAE

[AudioVAE](../inference/src/audio-vae.cpp)使用通道连续的 `[C,T,1]` 布局，将转置卷积权重重排为 `W_cat [Cin,K·Cout]`。
因果卷积无需未来帧，解码器按站点保存状态，跨调用复用历史信息（D11）。站点数为 `4 × 块数 + 1`：VoxCPM-0.5B 4 块 17 处，VoxCPM1.5 5 块 21 处（QCS8550 实测 host 影子 622 KB）。

- **预热**用参考音频末尾两个 patch，专用图只消费这两个 patch 的 latent 帧（VoxCPM1.5 为 8 帧，VoxCPM-0.5B 为 4 帧），避免前置补零经过卷积偏置后污染状态。
- **稳态**默认每积累 3 个 patch 解码一次。每次只处理新增的 12 个 latent 帧（VoxCPM-0.5B 为 6 帧），停止时输出剩余有效音频。z 布局为 `[6 帧历史 | 12 帧新区]`；历史前缀 6 帧来自 model.0 深度卷积 k7 的因果左邻域，是模型结构常量，引擎用 `static_assert` 将其绑定到 `AudioVAE::kStreamLatentHistory`。
- **回归对照**可用 `--vae-window` 恢复滚动 3 个 patch、逐轮重解码的旧路径。VoxCPM1.5 两条路径前 6 帧输出的 Pearson 为 0.999850。
- **采样率与 patch 长度**以 GGUF 为准（`voxcpm_audio_vae_config_sample_rate`、`encoder_rates` 乘积 × `patch_size`），`--manifest` 的值只做交叉校验，不一致即退出。

## 7. 部署与基准

### 7.1 设备与复验

两端只用 CPU，交叉编译目标为 `armv8.6-a+dotprod+i8mm`。主机构建仅供开发验证。
部署时同步同一构建的可执行文件和动态库、模型与分词器、克隆音色特征与转写、完整对拍数据。

| 设备 | 部署方式 | 三核限制与注意事项 |
|---|---|---|
| [SM6650](../inference/README.md#sm6650-部署与合成) | Android 16，NDK r27d，ADB | `OMP_NUM_THREADS=3 taskset e0`，绑定 CPU5～7。记录温度，约 45 °C 以上可能降频 |
| [QCS8550](../inference/README.md#qcs8550-部署与合成) | Ubuntu 22.04，AArch64 交叉编译，SSH/rsync | `OMP_NUM_THREADS=3 taskset -c 5-7`，同步 `libggml-cpu.so.0` 及其链接目标 |

换板、重新构建或更改影子配置后，先在目标设备上按[同一配置跑 L4](../inference/README.md#l2-与-l4-对拍)。
**未通过 L4 的配置，其合成音频和 RTF 均无效。** 合成和测速使用克隆音色，对拍使用原始录制数据。

### 7.2 ARM64 三核 CPU 基准

按[QCS8550 部署步骤](../inference/README.md#qcs8550-部署与合成)同步并通过 L4 后，在板端仓库的 `inference/` 目录运行。
Android 使用 [SM6650 部署命令](../inference/README.md#sm6650-部署与合成)和 `taskset e0`。
VoxCPM1.5 蒸馏版的在役影子配置已在 QCS8550 核对（2026-12-20）：LM `cpu_q4 + mlp`、prefill `cpu_q8`、DiT `cpu_q4 + mlp`（只重排 21 个 Q8_0）。keep-f16 候选（`*-f16-q4_0`、`*-fp16`）三个开关须全 `off`，否则恢复的 F16 会被再量化。VoxCPM-0.5B 蒸馏版用 `VOXCPM_DIT_QC=cpu_q4 VOXCPM_DIT_QC_SCOPE=mlp VOXCPM_PREFILL_QC=cpu_q8`。

```bash
mkdir -p ../assets/out
VOXCPM_LM_QC="${VOXCPM_LM_QC:-cpu_q4}" VOXCPM_LM_QC_SCOPE="${VOXCPM_LM_QC_SCOPE:-mlp}" \
VOXCPM_DIT_QC="${VOXCPM_DIT_QC:-cpu_q4}" VOXCPM_DIT_QC_SCOPE="${VOXCPM_DIT_QC_SCOPE:-mlp}" VOXCPM_PREFILL_QC=cpu_q8 \
OMP_NUM_THREADS=3 LD_LIBRARY_PATH="$PWD/build-qcs8550/ggml/src" \
  taskset -c 5-7 ./build-qcs8550/examples/tts-bin --backend cpu --threads 3 \
  --model ../models/voxcpm1.5-0.5b-distill-unified-q4_0.gguf \
  --tokenizer ../models/voxcpm-tokenizer.gguf \
  --prompt-feat ../assets/out/zero_shot_prompt_feat.npz --prompt-text "$(cat ../assets/zero_shot_prompt.txt)" \
  --text "你好，欢迎体验端侧语音合成。" --seed 42 \
  --timesteps 10 --enable-time-stretch --tempo 0.85 --out ../assets/out/tts.wav \
  >../assets/out/tts.log 2>&1
```

**RTF = (prefill 耗时 + decode 耗时) / 变速后音频时长**。统一时间单位，排除加载、建图和预热。
使用串行解码日志和 [rtf.awk](../inference/scripts/rtf.awk) 统计，取回音频和日志，报告板型、后端、绑核、线程数、影子配置、两段耗时、合计及 RTF。
在主机 `inference/` 目录执行 `awk -f scripts/rtf.awk ../assets/out/tts.log`。
日志中的 `prefill+decoder` 使用原速音频时长，`RTF_output` 包含建图、预热和背压，两者都与本节口径不同。

### 7.3 QCS8550 复测记录（VoxCPM-0.5B，2026-12-17）

以下为 VoxCPM-0.5B 蒸馏模型在[蒸馏 DiT 精度保护](quantization-qa.md#43-蒸馏-dit-精度保护)前的历史基准。VoxCPM1.5 适配后须重测：每轮音频从 80 ms 变为 160 ms，帧数和每帧耗时都不能与下表直接比较。
蒸馏模型，CPU5～7 均为 performance，3 线程，AR 与 VAE 串行。LM 和 DiT 使用 `cpu_q4`（范围 `mlp`），prefill 使用 `cpu_q8`。
派生日志确认 DiT 的 12 个 MLP 矩阵使用 Q4_0（9 个来自 Q8_0，3 个来自 F16），16 个注意力矩阵和 7 个顶层矩阵使用 Q8_0。

L2 全部通过。L4 的 cond0 最大绝对误差为 0，首帧 mu 余弦相似度为 0.999314，共生成 188 帧，在索引 187 正常停止。
本次录制覆盖索引 0～182，最后 5 帧现场采样。L4 使用原速音频，单独做克隆合成测速。

两句交替各跑三轮，均使用上述克隆输入、seed 42、10 步和 0.85 倍速。表中每行取该句 RTF 居中的一轮，同句三轮 WAV 逐字节一致。

| 目标文本 | Prefill | Decode | 合计 | 变速后时长 | RTF 中位数 |
|---|---:|---:|---:|---:|---:|
| 你好，欢迎体验端侧语音合成。 | 353 ms | 1853 ms | 2206 ms | 3.287750 s | 0.671 |
| 你好，欢迎体验 VoxCPM 语音合成模型。 | 369 ms | 3035 ms | 3404 ms | 5.357250 s | 0.635 |

两句分别生成 35 和 57 帧，平均每帧解码约 53 ms。较短一句的 prefill 占总计算时间的 16%，较长一句占 11%。
比较不同构建的 RTF 时应固定目标文本、音色、seed 和变速参数。

### 7.4 QCS8550 复测记录（VoxCPM1.5，2026-12-20）

蒸馏模型，CPU5～7 performance，3 线程，AR 与 VAE 串行，九列 DiT 回退 ggml。两句各自三轮，克隆音色、seed 42、10 步、0.85 倍速，三轮 WAV 逐字节一致，板温 47～50 °C。

| 配置 | 模型 | 帧数 | Prefill | Decode | 合计 | 变速后时长 | RTF 中位数 |
|---|---|---:|---:|---:|---:|---:|---:|
| 在役影子：LM `cpu_q4+mlp`，prefill `cpu_q8`，DiT `cpu_q4+mlp`（重排 21 个 Q8_0） | 默认 `q4_0` | 28 | 422 ms | 11611 ms | 12033 ms | 5.260794 s | 2.287 |
| 三开关全 `off` | `dit_fsq_lm10` 候选 | 30 | 1768 ms | 32733 ms | 34501 ms | 5.649932 s | 6.106 |

目标文本"你好，欢迎体验 VoxCPM 语音合成模型。"。每帧 418 ms 中 DiT 332、VAE 56、LM 15、FeatEncoder 15。对比同板 0.5B 在役配置的 0.826，**1.5 未达实时**：DiT 层数翻倍、序列由 5 列变 9 列，且五列 FMLAL 内核不命中而回退通用 ggml F16 矩阵乘（0.5B 上该内核曾把 DiT 从 115.7 降至 39.4 ms/帧）。默认 `q4_0` 的 L4 frame0 mu cos 为 0.998910 未达 0.999，按规则该行 RTF 仅作性能记录；`dit_fsq_lm10` 通过 L4 但三开关全关，无 I8MM 加速。

## 8. 设计决策记录

编号供其他文档引用。表中性能和精度数据来自决策时的实验，全部在 VoxCPM-0.5B 上得出，当前构建须按第 5、7 节复验。
D3～D7、D11 的结论与模型规模相关，VoxCPM1.5 适配后逐条复验：复验前沿用原决策，结论变化时追加新编号并保留原条目。

| 编号 | 决策 | 依据与结果 |
|---|---|---|
| D1 | 用 `tts-bin` 完成从 prefill 到音频的闭环 | L2 验证双 KV 与首步衔接。AR 会放大微小误差，L4 关注首帧和停止行为 |
| D2 | 两份 ggml 独立维护 | 构建需求不同，保持 Q4_0/Q8_0 核心算法逐字节一致，便于区分量化误差与实现差异 |
| D3 | LM 单步只将 MLP 降至 Q4_0 | FSQ 网格步长为 1/9，可吸收部分扰动。MLP 方案首帧 mu cos 为 0.999485，加速 1.12×。全层方案仅 0.9964，未通过 |
| D4 | 离线只量化 DiT 第 1～3 层的 SwiGLU | 第 0 层条件 token 激活峰值约 200，多步 ODE 放大误差，全 Q4 或全 Q8 均未通过 |
| D5 | AudioVAE 转置卷积使用 Q8_0 | 可重排为单次 GEMM，实测 SNR 33.7 dB |
| D6 | 词嵌入保留 Q8_0 | 查表误差经 24 层传播至 FSQ，Q4_K 实验有 8/14 项超差 |
| D7 | Prefill 使用 CPU REPACK I8MM | 测试矩阵形状下较普通布局快 3～6×，`tts-bin` 默认启用 Q8_0 影子 |
| D8 | 静态 KV 直接读写，按位置更新槽位 | 避免逐帧拼接前缀产生的二次方复制开销。单步图静态化后 LM 从 28.2 降至 22.5 ms/帧 |
| D9 | 门槛调整必须记录校准依据 | 绝对门槛受夹具幅值影响。L1 使用相对判据和 10% 护栏，校准时考虑 FP16 实现差异 |
| D10 | 随机输入只做压力测试 | 分布外激活经深层网络放大，数值验收使用真实录制的 `prefill.npz` |
| D11 | 流式 VAE 缓存因果卷积状态 | 每 3 个 patch 解码一次时，VAE 从 42.4 降至 16.5 ms/帧，解码 RTF 从 2.262 降至 1.940。每次聚合 1、2、3、5 个 patch 的输出逐位一致，与旧窗口路径的 Pearson 为 0.997 |
