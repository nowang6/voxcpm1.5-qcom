# VoxCPM1.5 高通 CPU 推理架构与设计决策

VoxCPM1.5 在 Linux x86_64 主机上导出、量化和验证，在高通 ARM64 设备上用三个 CPU 核合成语音。
VoxCPM1.5 官方 DiT 通过有条件、无条件两路计算 CFG。[CFG 蒸馏](../cfg-distill/README.md)学生 `k12_single_v1` 只算一路。默认 CFG-PTQ 产物 `q4_0` 的 L0 通过，L1 与主机 L2 未通过，详见[量化验收快照](../quantization/README.md#验收快照)。
唯一合成入口 `tts-bin` 接收目标文本、参考音色特征和转写，输出 44.1 kHz PCM16 WAV。

主机[日常测试](../inference/unit-test-plan.md)共 27 项。默认 P-full + A12 仅开启 DiT MLP 重排，已通过主机与 QCS8550 L4。原版 [GPTQ149-A12](../quantization/q8-gptq-refine-results.md) 关闭三个影子开关后通过主机与 QCS8550 L4；`dit_fsq_lm10` 已通过 SM6650 L4。评测特征和脚本已迁移，质量评分待实测。两端对照见[项目性能与验收](performance-and-acceptance.md)。

- 修改模型或量化策略时，先核对[产物契约](../model-export/README.md#产物契约)和[验收范围](#5-验证与误差归因)。
- 修改推理代码时，先看[生成流程](#3-一次合成如何执行)和[运行时约束](#6-推理运行时)。
- 调整运行时精度时，先看[影子权重的作用范围和派生日志](shadow-weights.md)。
- 上板前检查[部署与基准](#7-部署与基准)。历史取舍和实测依据见[决策记录](#8-设计决策记录)。

## 1. 系统边界

```text
主机
  官方权重（可替换为同版本的 CFG 单分支 DiT）→ model-export → FP16 GGUF → quantization → 混合精度 GGUF
  tokenizer.json → model-export → 分词器 GGUF
  参考音频 → 重采样 → AudioVAE encoder → zero_shot_prompt_feat.npz（原仓不降噪）
  原仓真实推理 → assets/mock/ → 量化验收与推理对拍

设备
  混合精度 GGUF → WeightStore 原权重 → 按阶段派生影子权重
  原权重与影子权重 + 分词器 GGUF + 参考特征与转写 + 目标文本 → tts-bin → WAV
```

## 2. 子工程与数据交接

[导出](../model-export/README.md)、[量化](../quantization/README.md)和[推理](../inference/README.md)独立构建、互不链接。
三者通过 GGUF 交换模型和分词器，通过 `assets/mock/` 共享对拍数据。模型布局、张量数量、分词器和参考音色特征的格式见[导出产物契约](../model-export/README.md#产物契约)。
量化使用 ggml 0.9.7，推理使用 ggml 0.22.0。两份源码禁止互换或单向同步，Q4_0 和 Q8_0 核心算法须逐字节一致（D2）。

[CFG 蒸馏](../cfg-distill/README.md)已训练 VoxCPM1.5 学生 DiT `k12_single_v1`，默认导出使用 `final` 检查点，质量评测待完成。[评测](../eval/README.md)在主机上用 `eval_all.sh` 对设备输出计算 CER/WER、SIM 和 DNSMOS。
[第二阶段 DiT 量化感知蒸馏](../dit-qat-distill/README.md)冻结该学生作为教师，训练同结构伪量化学生。训练和评测都在主机完成。两阶段的输入输出见[蒸馏总览](distillation.md)和[模型变体](model-variants.md)。

[DiT 精度布局表](../config/dit_layouts.json)由 dit-qat-distill 和 model-export 分别读取。每行依次指定第 0 层 MLP、第 1～7 层 MLP、全部注意力矩阵的类型。两个工程各自推导计数，顶层矩阵固定为 F16。

## 3. 一次合成如何执行

[`tts.cpp`](../inference/tts.cpp)解析参数、应用影子权重默认值并初始化播放接口。
[`TtsEngine`](../inference/tts/tts_engine.cpp)负责从加载到写盘的完整流程。每轮自回归（AR）生成一个 patch，含 4 个 latent 帧。
每帧对应 1764 个采样点，所以每轮产生 7056 个采样点，即 44.1 kHz 原速 160 ms 音频。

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
  curr_embed + FSQ 输出 → ResidualLM → 与 FSQ 输出分别投影并相加 → 下一轮 mu
  当前 patch → 下一轮 cond
```

1. **生成 patch**。[UnifiedCFM](../inference/src/unified-cfm.cpp)执行 10 步 Euler 求解。VoxCPM1.5 官方版采用有条件和无条件两个分支合成 batch 计算 CFG，每步为 2 × 9 行（1 个条件向量、4 个前缀位置、4 个带噪位置）。VoxCPM1.5 CFG 单分支模型每步只算一路 9 行，`cfg_mlp` 将训练时的 `w` 编入时间条件，推理保持 `cfg_value = w = 2.0`、dt 嵌入输入为零。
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
| DiT 第 0 层以外的 SwiGLU 矩阵 | Q8_0 | 第 0 层存在激活离群值，其他 DiT 权重保留 F16（D4），共 21 个 Q8_0 矩阵 |
| 词嵌入、双 LM、FeatEncoder、FSQ 和相关投影的其余矩阵 | Q8_0 | 限制误差进入深层网络和 FSQ（D3、D6） |
| AudioVAE 转置卷积核 | Q8_0 | 运行时重排成单次 GEMM 的权重（D5） |
| AudioVAE 可分块的普通卷积核 | Q4_0 | 折叠后行宽无法被 32 整除时保留 F16 |

ggml 沿行宽分块，直接使用卷积核宽度常常无法对齐。量化器把三维卷积核折叠成二维，保持扁平元素顺序不变。
运行时再按计算布局重排转置卷积权重。实验类型与完整优先级见[量化说明](../quantization/README.md)。

默认 CFG 单分支模型解码器含 16 个 Q4_0 和 5 个 Q8_0 张量。L0 检查文件内容，L1 不覆盖 DiT 和 VAE 前向。D4 的量化范围仍须结合多语句 L4 与[同源回放](quantization-qa.md#41-cfg-单分支-dit-开环对拍)复验。

## 5. 验证与误差归因

先固定实现和输入，再改变权重精度。导出阶段用 `python -m tools.verify` 对照原仓的五个模块和 prefill，
CFG 单分支模型另用 `python -m tools.verify_distill` 检查估计器单步和 10 步轨迹。两者均使用同权重、同输入、CPU FP32，阈值为 `1e-6`。
VoxCPM1.5 已重录 `assets/mock/`。如需修改 L1 和 L2 门槛，须按[量化 QA](quantization-qa.md#65-门槛变更规则)重新校准。

| 层级 | 要回答的问题 | 工具与判据 |
|---|---|---|
| L0 | 文件是否正确量化？ | [run_qa.sh](../quantization/run_qa.sh)检查类型分布、反量化误差上界及 F16 字节一致性 |
| L1 | 权重精度变化对模型有多大影响？ | 同一脚本先做 FP16 自对照，**只以真实录制的 `prefill.npz` 为主验收依据**。单步用于定位，随机压力输入只做结构断言和诊断 |
| L2 | C++ prefill 能否正确接入首步？ | [voxcpm-prefill-forward](../inference/tools/prefill_forward.cpp)比较中间量、FSQ 格点、双 KV 和首步输出，退出码 0 表示通过 |
| L3 | 影子权重在目标 CPU 上有何收益？ | 同设备、绑核、输入和生成参数下做 A/B，核对实际派生记录，分别跑 L4 |
| L4 | 实际配置能否完成闭环生成？ | `tts-bin --timesteps 10 --x0-dir …/captures` 固定录制噪声，要求 cond0 校验通过、首帧 mu 余弦相似度 ≥ 0.999、stop 正常触发 |
| CFG 单分支 DiT 专项 | 固定输入后，DiT 的误差集中在哪些帧？ | [voxcpm-dit-replay](../inference/tools/dit_replay.cpp) 逐帧对照同源 FP32 参考，记录误差分布。仅优化计算内核时，还须在同一设备验证优化前后的数值等价性 |

**覆盖边界**。L0 检查全文件，L1 主验收和 L2 只执行 prefill 及其与单步的衔接。
首帧 mu 是 DiT 的输入，无法单独证明 DiT 输出正确。改动 DiT 或 VAE 后还要检查 L4 的 latent、停止行为和音频。闭环误差会逐帧累积，整段波形相关性仅供参考。

[录制工具](../model-export/tools/record_mock.py)固定全局随机种子，生成接口显式接收 `seed=20260920`。不同录制批次的输入可能不同，见[导出回归记录](../model-export/README.md#导出回归记录)。L2 和 L4 必须同步原始 `assets/mock/` 整包。

- `manifest.json` 记录文本、超参数、来源和帧数。`prefill.npz` 提供输入及参考中间量，`lm_init.npz` 保存双 KV 和末位状态，`lm_steps.npz` 用于单步回放。
- `captures/` 保存各帧的 mu、cond、x0、参考 latent 和解码窗口。`reference.wav` 提供波形参照。超过录制帧数后允许现场采样，录制范围内发生回退须检查缺帧。
- `references/cfg/k12_single_v1/dit.npz` 保存 1.5 学生检查点的开环参考，帧数与同批 `manifest.json` 的 `num_frames` 一致。官方 L4 首帧 latent 的 0.996 门槛不适用于这份参考。QCS8550 和 SM6650 各自按[CFG 单分支 DiT 专项验收](quantization-qa.md#67-cfg-单分支-dit-专项验收)核对权重、回放结果和加速路径。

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

默认部署 P-full + A12 关闭 Prefill 和 LM 影子，仅重排 21 个 DiT Q8_0 矩阵。原版 A12 关闭三项影子。下表列出基础量化策略的复验配置。

| 调用阶段 | `q4_0` 复验配置 | 影响范围 |
|---|---|---|
| Prefill | `VOXCPM_PREFILL_QC=cpu_q8` | 序列前向使用 Q8_0 副本，L2 工具默认关闭此项 |
| LM 单步 | `VOXCPM_LM_QC=cpu_q4`，范围 `mlp` | 双 LM 的 MLP 使用 Q4_0 副本，与 prefill 分开选择 |
| DiT（VoxCPM1.5 CFG 单分支模型） | `VOXCPM_DIT_QC=cpu_q4`，范围 `mlp` | 保持 44 个 F16 矩阵，只重排第 1～7 层的 21 个 Q8_0 SwiGLU 矩阵。QCS8550 已核对 `q8_copy=21`、转精度计数全 0。DiT 全 F16 的候选（如 `dit_fsq_lm10`）无 Q8_0 可重排，关闭影子后无 DiT 派生日志，此时三个 QC 开关须全 `off` |
| DiT（VoxCPM1.5 官方版） | `off` | 精度保护只对 CFG 单分支模型生效，`cpu_q4 + mlp` 会把 8 层的 24 个 MLP 矩阵降为 Q4_0，因此官方版关闭 DiT 影子 |

[DiT](../inference/src/unified-cfm.cpp)预计算时间条件表和 F32 常量。VoxCPM1.5 每条分支有 1 个条件向量、4 个前缀位置和 4 个带噪位置，共 9 列。官方双分支使用 ggml。

[九列原生内核](../inference/README.md#dit-九列矩阵乘法)只处理 CFG 单分支的连续矩阵。F16 分成 5+4 列计算，保持四组 F32 归约。第 1～7 层的 21 个 Q8_0 SwiGLU 矩阵复用受保护的 CPU_REPACK 权重。当前 ggml 0.22 的 ARM I8MM 将其按 `q8_0_4x8` 交错排列，四行共用一个 136 字节块。静态图先把每列激活按 32 个值动态量化，再由[融合内核](../inference/src/dit-matmul-q8.cpp)读一遍权重，同时执行前八列 SMMLA 和尾列 SDOT。每块先算 INT32 点积，再按原顺序缩放和 F32 累加。权重由模型持有，打包激活由 arena 复用。若更新 ggml，须先复核 REPACK 布局、激活舍入和逐位等价性。

[P1-D](../inference/README.md#p1-d-dit-九列-q8-融合复验) 可选用同层 Gate/Up 共享的 Q8 激活和融合的 SwiGLU 打包节点。九列激活按五对输入 SMMLA，尾列配零列，每块激活占 400 字节。权重保持原状，打包张量仍由本图 arena 管理。
[行分配](../inference/src/dit-matmul-split.cpp)在九列内核中按线程划分连续输出行。F16 以一行为单位，Q8_0 以四行为单位。线程与物理核一一绑定时可以按两轮测量的耗时加权，条件不足时均分。两种方式的输出逐位一致。
做 A/B 时按[影子权重专题](shadow-weights.md)限制范围或层号，并核对日志中实际派生的类型和数量。

### 6.4 流式 AudioVAE

[AudioVAE](../inference/src/audio-vae.cpp)使用通道连续的 `[C,T,1]` 布局，将转置卷积权重重排为 `W_cat [Cin,K·Cout]`。
因果卷积无需未来帧，解码器按站点保存状态，跨调用复用历史信息（D11）。站点数为 `4 × 块数 + 1`，5 个解码块共 21 处（QCS8550 实测 host 影子 622 KB）。

- **预热**用参考音频末尾两个 patch，专用图只消费这两个 patch 的 latent 帧（共 8 帧），避免前置补零经过卷积偏置后污染状态。
- **稳态**默认每积累 3 个 patch 解码一次。每次只处理新增的 12 个 latent 帧，停止时输出剩余有效音频。z 布局为 `[6 帧历史 | 12 帧新区]`；历史前缀 6 帧来自 model.0 深度卷积 k7 的因果左邻域，是模型结构常量，引擎用 `static_assert` 将其绑定到 `AudioVAE::kStreamLatentHistory`。
- **回归对照**可用 `--vae-window` 恢复滚动 3 个 patch、逐轮重解码的旧路径。VoxCPM1.5 两条路径前 6 帧输出的 Pearson 为 0.999850。
- **采样率与 patch 长度**以 GGUF 为准（`voxcpm_audio_vae_config_sample_rate`、`encoder_rates` 乘积 × `patch_size`），`--manifest` 的值只做交叉校验，不一致即退出。

## 7. 部署与基准

### 7.1 设备与复验

两端只用 CPU，交叉编译目标为 `armv8.6-a+dotprod+i8mm`。主机构建仅供开发验证。
部署时同步同一构建的可执行文件和动态库、模型与分词器、克隆音色特征与转写、完整对拍数据。

| 设备 | 部署方式 | 三核限制与注意事项 |
|---|---|---|
| [SM6650](../inference/README.md#sm6650-部署与合成) | Android 16，NDK r27d，ADB | `OMP_NUM_THREADS=3 taskset e0`，绑定 CPU5～7（Cortex-A720，2.208、2.208、2.304 GHz，支持 dotprod、I8MM、FMLAL；CPU0～3 为 Cortex-A520）。记录温度，约 45 °C 以上可能降频 |
| [QCS8550](../inference/README.md#qcs8550-部署与合成) | Ubuntu 22.04，AArch64 交叉编译，SSH/rsync | `OMP_NUM_THREADS=3 taskset -c 5-7`，同步 `libggml-cpu.so.0` 及其链接目标 |

换板、重新构建或更改影子配置后，先在目标设备上按[同一配置跑 L4](../inference/README.md#l2-与-l4-对拍)。
**未通过 L4 的配置，其合成音频和 RTF 均无效。** 合成和测速使用克隆音色，对拍使用原始录制数据。

### 7.2 ARM64 三核 CPU 基准

按[推理说明](../inference/README.md#rtf-测量)执行部署、L2、同配置 L4 和克隆合成。QCS8550 使用 `taskset -c 5-7`，SM6650 使用 `taskset e0`。两端均设置 `OMP_NUM_THREADS=3`，固定 `--backend cpu --threads 3 --timesteps 10 --enable-time-stretch --tempo 0.85`。
**RTF = (prefill 耗时 + decode 耗时) / 变速后音频时长**。统一时间单位，排除加载、建图和预热。
使用串行解码日志和 [rtf.awk](../inference/scripts/rtf.awk) 统计，取回音频和日志，报告板型、后端、绑核、线程数、影子配置、两段耗时、合计及 RTF。
在主机 `inference/` 目录执行 `awk -f scripts/rtf.awk "../assets/out/$run.log"`，其中 `run` 由 QCS8550 合成命令设置。
日志中的 `prefill+decoder` 使用原速音频时长，`RTF_output` 包含建图、预热和背压，两者都与本节口径不同。

### 7.3 基准对照条件

比较不同构建时固定板型、目标文本、参考音色、seed、模型和影子开关。交错运行并记录温度，分别报告中位数。当前数据见[端侧性能与验收](performance-and-acceptance.md)。

### 7.4 QCS8550 复测记录（VoxCPM1.5，2026-12-20）

CFG 单分支模型，CPU5～7 performance，3 线程，AR 与 VAE 串行，九列 DiT 回退 ggml。两句各自三轮，克隆音色、seed 42、10 步、0.85 倍速，三轮 WAV 逐字节一致，板温 47～50 °C。

| 配置 | 模型 | 帧数 | Prefill | Decode | 合计 | 变速后时长 | RTF 中位数 |
|---|---|---:|---:|---:|---:|---:|---:|
| 在役影子：LM `cpu_q4+mlp`，prefill `cpu_q8`，DiT `cpu_q4+mlp`（重排 21 个 Q8_0） | 默认 `q4_0` | 28 | 422 ms | 11611 ms | 12033 ms | 5.260794 s | 2.287 |
| 三开关全 `off` | `dit_fsq_lm10` 候选 | 30 | 1768 ms | 32733 ms | 34501 ms | 5.649932 s | 6.106 |
| 仅 DiT `cpu_q4+mlp`（重排 21 个 Q8_0），LM 与 prefill `off` | [dit-qat-distill 冒烟](../dit-qat-distill/README.md#06-导出与推理链路p-smoke2026-12-20) `fsq_lm10` 候选（DiT 21 个 Q8_0，2026-12-20） | 30 | 1797 ms | 12846 ms | 14648 ms | 5.645261 s | 2.595 |
| 三开关全 `off` | 同上 | 29 | 1805 ms | 15909 ms | 17714 ms | 5.447846 s | 3.252 |

目标文本"你好，欢迎体验 VoxCPM 语音合成模型。"。每帧 418 ms 中 DiT 332、VAE 56、LM 15、FeatEncoder 15。该构建的九列矩阵乘回退 ggml，尚未实时。默认 `q4_0` 的 L4 frame0 mu cos 为 0.998910 未达 0.999，按规则该行 RTF 仅作性能记录；`dit_fsq_lm10` 通过 L4 但三开关全关，无 I8MM 加速。dit-qat-distill 冒烟候选与 `dit_fsq_lm10` 的非 DiT 字节相同、DiT 的 21 个 MLP 为 Q8_0，因此可重排进 I8MM（DiT 每帧 452 → 332 ms），L4 通过（frame0 mu cos 0.999239，`q8_copy=21`，转精度计数全 0）；该检查点只训了 40 步，数值接近 PTQ，两行仅证明链路与收益来源，不代表 QAT 质量。同一默认策略 `q4_0` 在 QCS8550 三开关全 `off` 时 frame0 mu cos 为 0.999274 通过，说明默认版 L4 未过的首帧偏差来自 LM MLP → Q4_0 的运行时影子，而非文件精度。

### 7.5 QCS8550 九列内核

2026-12-21，QCS8550 Ubuntu ARM64，CPU5～7 performance、三线程、串行解码。用 `cfg-qat-P-smoke-fsq_lm10` 验证内核。固定 LM 和 prefill 影子为 `off`，DiT 为 `cpu_q4 + mlp`，四组均为 `q8_copy=21`、转精度计数全零。该检查点只训练了 40 步，数据用于比较计算路径。旧默认 `q4_0` 的全影子配置仍未通过 L4，不能用 §7.4 的 2.287 计算本次加速比。

- 同一构建的 [72 组九列测试](../inference/tests/dit_matmul9_test.cpp)与 ggml 逐位相同，行分配测试通过。主机和板端 L2 通过，主机三开关全关时 L4 的 mu cos 为 0.999373。
- 板端四组 L4 的 cond0 最大绝对误差为 0，mu cos 均为 0.999239，均在索引 127 正常停止。128 帧 latent 哈希和 WAV 完全一致。按 `off / f16 / q8 / all` 排列，L4 的 DiT 均值为 332.1 / 127.1 / 310.2 / 108.5 ms/帧。
- [同源开环](quantization-qa.md#67-cfg-单分支-dit-专项验收)使用本批 142 帧录制和 P-smoke 自身的 FP32 参考。四组 CSV 和 F32 输出逐字节一致，平均 cos 0.999898416，最低 0.997251153（索引 13）。开环长度由录制决定，闭环帧数由 stop 决定。
- 双内核的四种 F16 与两种 Q8_0 形状分别按两窗测量加权，实测 CPU 为 5、6、7。复用原有 21 个 CPU_REPACK 副本，新增持久权重 0 字节。Q8_0 激活打包节点最多占 41,472 字节。四组 L4 在 DiT reserve 后的共享计算缓冲区均为 86,630,912 字节。
- 独立回归 `dit_fsq_lm10` 全 F16 DiT 候选，三个影子开关全关。板端 L2 通过，`off` 与 `f16` 的 L4 均通过，mu cos 为 0.999239。两组 133 帧 latent 哈希及 WAV 完全一致，DiT 均值由 997.8 降至 203.2 ms/帧。

固定上节克隆音色与目标文本，seed 42、10 步、tempo 0.85，四组交错各跑五轮。启动前 CPU 热区最高温 60.1～66.0 °C。每轮 30 帧，变速后 5.645261 s。各组的克隆 trace 逐帧 latent 哈希一致，20 份测速 WAV 与基线逐字节一致。DiT 列取五轮每帧均值的中位数，其他列来自该组 RTF 居中的一轮。

| VOXCPM_DIT_MATMUL9 | DiT ms/帧 | Prefill ms | Decode ms | 合计 ms | RTF 中位数 |
|---|---:|---:|---:|---:|---:|
| `off` | 332.3 | 1808 | 12856 | 14664 | 2.598 |
| `f16` | 126.4 | 1791 | 6789 | 8580 | 1.520 |
| `q8` | 310.4 | 1806 | 12203 | 14009 | 2.482 |
| `all`（QCS8550 默认） | 108.2 | 1792 | 6220 | 8012 | 1.419 |

双内核使 DiT 加速 **3.07 倍**，RTF 降低 45.4%，仍未达到实时。代表轮 decode 为 207.3 ms/帧，VAE 摊销 58.84 ms/帧，LM 和 FeatEncoder 分别为 26.1 和 15.5 ms/次（各 29 次）。短句 prefill 占计算时间 22.4%。

单独开启算子画像，基线 DiT 的 F16 和 Q8_0 矩阵乘分别为 260.5 和 67.2 ms/帧。双内核下 FMLAL 为 48.6、I8MM 为 48.2、Q8_0 激活打包为 2.7 ms/帧。画像包含逐节点回调开销，只用于归因。Linux 仅在识别出 `QCS_KALAMAP` 时默认开启两条路径，其他平台在独立验收前沿用 ggml。设置 `VOXCPM_DIT_MATMUL9=off` 可恢复原路径。

### 7.6 SM6650 复测记录（VoxCPM1.5，2026-12-22）

`dit_fsq_lm10` 候选，三个影子开关全关，CPU5～7 performance、3 线程、串行解码，克隆音色、seed 42、10 步、0.85 倍速，每句三轮取 RTF 居中轮。短句 28 帧，变速后 5.261361 s；长句 93 帧，17.498707 s。热区 30.6～45.7 °C。完整配置矩阵、内核修复与产物哈希见[SM6650 复测](performance-and-acceptance.md#sm6650-复测2026-12-22)。

| 配置 | 句 | 帧数 | Prefill | Decode | 合计 | 变速后时长 | DiT ms/帧 | RTF 中位数 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 常规部署，九列 `off`（Android 默认） | 短 | 28 | 2480 ms | 49288 ms | 51768 ms | 5.261361 s | 1625 | 9.839 |
| 九列 `f16` | 短 | 28 | 2478 ms | 10865 ms | 13343 ms | 5.261361 s | 253 | 2.536 |
| A4 + 九列 `f16` | 短 | 28 | 817 ms | 10854 ms | 11671 ms | 5.261361 s | 253 | 2.218 |
| 常规部署，九列 `off` | 长 | 93 | 4365 ms | 163593 ms | 167958 ms | 17.498707 s | 1626 | 9.598 |
| A4 + 九列 `f16` | 长 | 93 | 1391 ms | 35889 ms | 37280 ms | 17.498707 s | 253 | 2.132 |

目标文本与 QCS8550 相同。常规部署的 DiT 占 decode 的 92%，VAE 摊销 71 ms/帧，双 LM 与 FeatEncoder 分别为 50 和 16 ms/次。A4 + 九列 `f16` 下每帧 388 ms 中 DiT 253、VAE 71、LM 50、FeatEncoder 16。九列 `f16` 使 DiT 加速 **6.4 倍**，RTF 由 9.839 降至 2.536；叠加 A4 后为 2.218，较常规部署降低 77.5%，仍未达到实时。所有配置的 L4 均通过（首帧 mu cos 0.999301，128 帧停止），27 份计时 WAV 与 R0 逐字节一致。A4 单独降低 3.2%，再叠加 B4 与 Q8 Lane（AB、P1-A）共降低 4.3%；这些 VAE 路径在修复兼容 SDOT 的乘加收缩后才逐位，见 D14。

## 8. 设计决策记录

D1～D11 保留原编号和决策时的实验数据。数据来自旧版 VoxCPM-0.5B（4 层 CFG 单分支 DiT、每个 patch 2 帧、16 kHz），完整实验归档可在 Git 提交 `c5ad93b` 的 `docs/` 目录追溯，当前构建须按第 5、7 节复验。
D3～D7、D11 与模型规模相关。更新结论时追加新编号并保留原条目。D12～D13 为 VoxCPM1.5 CFG 单分支 DiT 的 QAT 结论（2026-12-22，[W8A8 方案 §6](../dit-qat-distill/docs/qat-w8a8-plan.md)）。D14 为 VAE 兼容 SDOT 内核的浮点收缩约束（2026-12-22，[SM6650 复测](performance-and-acceptance.md#sm6650-复测2026-12-22)）。

| 编号 | 决策 | 依据与结果 |
|---|---|---|
| D1 | 用 `tts-bin` 完成从 prefill 到音频的闭环 | L2 验证双 KV 与首步衔接。AR 会放大微小误差，L4 关注首帧和停止行为 |
| D2 | 两份 ggml 独立维护 | 构建需求不同，保持 Q4_0/Q8_0 核心算法逐字节一致，便于区分量化误差与实现差异 |
| D3 | LM 单步只将 MLP 降至 Q4_0 | FSQ 网格步长为 1/9，可吸收部分扰动。MLP 方案首帧 mu cos 为 0.999485，加速 1.12×。全层方案仅 0.9964，未通过 |
| D4 | 离线只量化 DiT 第 1～3 层的 SwiGLU | 第 0 层条件 token 激活峰值约 200，多步 ODE 放大误差，全 Q4 或全 Q8 均未通过 |
| D5 | AudioVAE 转置卷积使用 Q8_0 | 可重排为单次 GEMM，实测 SNR 33.7 dB |
| D6 | 词嵌入保留 Q8_0 | 查表误差经 24 层传播至 FSQ，Q4_K 实验有 8/14 项超差 |
| D7 | Prefill 使用 CPU REPACK I8MM | 测试矩阵形状下较普通布局快 3～6×，基础 `q4_0` 复验启用 Q8_0 影子 |
| D8 | 静态 KV 直接读写，按位置更新槽位 | 避免逐帧拼接前缀产生的二次方复制开销。单步图静态化后 LM 从 28.2 降至 22.5 ms/帧 |
| D9 | 门槛调整必须记录校准依据 | 绝对门槛受夹具幅值影响。L1 使用相对判据和 10% 护栏，校准时考虑 FP16 实现差异 |
| D10 | 随机输入只做压力测试 | 分布外激活经深层网络放大，数值验收使用真实录制的 `prefill.npz` |
| D11 | 流式 VAE 缓存因果卷积状态 | 每 3 个 patch 解码一次时，VAE 从 42.4 降至 16.5 ms/帧，解码 RTF 从 2.262 降至 1.940。每次聚合 1、2、3、5 个 patch 的输出逐位一致，与旧窗口路径的 Pearson 为 0.997 |
| D12 | CFG 单分支 DiT 的 QAT 只做权重伪量化训练，按含激活路径选模 | 端侧开环偏差主要来自 ggml 对量化权重矩阵乘输入的动态 Q8_0 激活量化（[退化分析 §7.4](../dit-qat-distill/docs/training-P-lr1e-6-degradation.md)），该口径的激活伪量化 STE 在 P、A 两种布局的 2,000 步对照中均未超过仅权重训练：含激活 rel_l2 P 为 1.542e-2 对 1.457e-2，A 为 2.496e-2 对 2.322e-2，训练 Lv 降幅 15%～18% 对 76%。激活量化误差是输入相关的零均值噪声，恒等 STE 下权重只能补偿其偏置部分；仅权重训练的收益会迁移到含激活路径（rel_l2 −24% / −23%）。P 布局配方为 lr 1e-7 + 固定块尺度 + 单步目标，`--select_path alt` |
| D13 | 全部 decoder Q8 的 A 布局不投入训练，候选转向 M 或 Q/K 保留 F16 的保护布局 | 两路径 PTQ 的含激活 p1：P 0.9748、M 0.9649、A 0.9207，M→A 的 32 个注意力矩阵贡献主要退化（Lv@0.7 +92%），首层 MLP 代价温和（P→M p1 −0.010，与 D4 的旧模型结论不同）。A 经 2,000 步仅权重训练后含激活 rel_l2 2.32e-2，仍比未训练的 P 高 20%。A 的板端收益未测：量化器尚无 `--dit-layout`，端侧只允许重排 P 的 21 个 SwiGLU 矩阵 |
| D14 | VAE 兼容 SDOT 内核的逐块乘加与 ggml `ggml_vec_dot_q8_0_q8_0` 同用 `vmlaq` 内建函数，并沿用 ggml-cpu 目标的编译器默认浮点收缩，不得为该文件单独关闭收缩 | 兼容内核靠复现 ggml 的归约顺序保持逐位。NDK clang 把 `vmlaq_n_f32`/`vmlaq_f32` 收缩为 FMLA，GCC 不收缩；原实现写成显式 `vmul`+`vadd`/`vfma` 并加 `-ffp-contract=off`，在 QCS8550（GCC）逐位，在 SM6650（clang）差 1 ulp：`prefill-matmul-test`、`vae-repack-test`、`vae-stream-kernel-test` 失败，B4 与 AB 的 WAV 与 R0 不逐位（max\|Δ\|=233/32768）。修复后三个测试在 SM6650 通过，B4、AB、P1-A 的 L4 与计时 WAV 恢复逐位；QCS8550 按 GCC 不收缩的性质数值不变，修复后未复测 |
| D15 | 修正 D14 对 GCC 的推断。QCS8550 的 GCC 11 单行 SDOT 路径显式保留乘法舍入，双行继续用 `vmlaq_f32`，NDK clang 维持 D14 | 反汇编确认 ggml 单行 `vmlaq_n_f32` 生成 FMUL 和 FADD，双行 `vmlaq_f32` 生成 FMLA。兼容内核原先两者均为 FMLA，导致 `vae-repack-test full` 在 Q8_0 1024×128×16 三线程下相差 1 ulp。换编译器后须用同构建的测试和推理程序复验。 |

## 9. 代码检查与守卫

提交前检查统一由仓库根的 [`scripts/lint.sh`](../scripts/lint.sh) 执行，`git commit` 时经 `.pre-commit-config.yaml` 自动触发（`repo: local` + `language: system` 的本地钩子，不克隆远程仓库，运行不依赖网络）。检查分两层：通用静态检查，以及从硬约束派生的项目守卫。

### 9.1 通用静态检查

| 类别 | 工具 | 配置 | 覆盖范围 |
|---|---|---|---|
| Python 静态检查 | ruff | `ruff.toml` | 仓库根统一配置，规则集 `E W F I B UP C4 SIM BLE`，行宽 120，最低版本 py310。覆盖 `model-export` / `dit-qat-distill` / `cfg-distill` / `quantization` / `eval` / `scripts` 六个目录的首方 Python；排除 `third_party/`（vendored ggml、sonic、speakerlab）与 `cfg-distill/voxcpm/`（官方包，保持与上游同构） |
| C++ 格式 | clang-format | `.clang-format` | 只用于首方 C++。**增量生效**：只强制「本次新增的文件」和「在 HEAD 中已经符合本格式的文件」，不因触碰旧文件而触发大面积重排。把存量文件纳入管辖的方法是单独做一次纯格式提交 `clang-format -i <file>` |
| C++ 静态分析 | clang-tidy | `.clang-tidy` | **不进提交钩子**（单 TU 秒级，太慢），供 clangd 与按需全量检查使用。只保留正确性与性能类检查，且只报告首方头文件的诊断 |
| shell 静态检查 | shellcheck | 内置 | `-S warning`：只报 warning 及以上，info/style 级多为有意写法（设备端变量展开、列表分词） |
| 空白与冲突标记 | `git diff --check` | — | 暂存 diff 中的行尾空白和冲突标记；`third_party/` 同样排除，避免污染 vendored 树 |

### 9.2 项目守卫

守卫把 `AGENTS.md` 的硬约束写成可执行检查，越界即 FAIL。G1、G2 的绕过需要显式开关或人工说明，不能静默放行。

| 编号 | 守卫 | 约束出处 |
|---|---|---|
| G1 | `inference/third_party/ggml/` 与 `quantization/third_party/ggml/` 的改动一律拦截。确属有意修改须以 `VOXCPM_ALLOW_VENDORED_EDIT=1` 提交，并在提交说明里写明原因与对拍结论 | 两棵 vendored ggml 版本不同（量化 0.9.7 / 推理 0.22.0），禁止互换或单向同步 |
| G2 | 两棵 vendored ggml 的 Q4_0/Q8_0 核心实现（7 个量化/反量化函数 + `block_q4_0` / `block_q8_0` 两个结构体）必须逐字节一致 | D2；L2 对拍可归因的前提——不一致时误差无法区分是量化还是实现差异 |
| G3 | `quantization/` 的 cmake 配置必须带 `-DGGML_OPENMP=OFF`；Android 交叉编译必须带 `-DGGML_CPU_ARM_ARCH=armv8.6-a+dotprod+i8mm` | 前者本机 libomp 运行期加载失败；后者 NDK 基线会静默丢 dotprod/I8MM |
| G4 | QCS8550 上启动 `tts-bin` / `voxcpm-prefill-forward` 必须带 `taskset -c 5-7`（或掩码 `e0`）和 `OMP_NUM_THREADS=3`；`tts-bin` 还须显式 `--backend cpu --threads 3` | 端侧运行章节的固定配方，避免绑核和线程数漂移使 RTF 不可比 |
| G5 | shell 脚本必须显式声明 strict 模式：`set -euo pipefail`。有意不用 `-e` 的（重试循环、自行管理退出码）须在 `set` 行上方写 `# lint: no-set-e: 原因` | 未定义变量按空串处理会掩盖拼写错误；管道中间命令失败会被吞掉 |

### 9.3 用法

```bash
bash scripts/lint.sh            # 只检查暂存区文件（提交钩子的行为）
bash scripts/lint.sh --all      # 检查全部首方文件（已跟踪 + 未跟踪）
bash scripts/lint.sh --strict   # 缺少工具视为失败，而不是跳过
bash scripts/lint.sh --verbose  # 逐项列出通过项
pre-commit run                 # 等价于只检查暂存区
```

工具缺失时默认打印 SKIP 并继续（`--strict` 下视为失败）：`uv tool install ruff clang-format shellcheck`。绕过提交钩子用 `git commit --no-verify`，不建议。

lint 之外，`quantization/run_tests.sh` 是量化子工程的快速单元测试入口（C++ CTest、Python 单测、微型 GGUF 集成测试，合计约 2 s，不依赖真实权重与设备），改动 `quantization/src/`、`quantize.cpp` 或 `validate_*.py` 后运行；它同样不替代 L0～L4，详见 [quantization/README.md「快速测试」](../quantization/README.md#快速测试)。

### 9.4 有意关闭的检查

关闭项及理由写在配置文件的注释里，改动前先读注释：

- **ruff format**：会整体重排存量代码，淹没对拍相关的 diff 归因。C++ 侧的 clang-format 已改为增量模式解决同一问题。
- **S101（assert）**：`validate_*.py` / `verify.py` 的 assert 是 QA 门槛表的硬断言，属设计而非缺陷。
- **clang-tidy 进钩子**：单 TU 秒级太慢。另关掉实测噪声过大的 `readability-identifier-naming`（全量 895 处冲突）、`bugprone-narrowing-conversions`、`bugprone-signed-bitwise`、`concurrency-mt-unsafe`、`performance-enum-size`。
- **类型检查**：仓库没有 mypy / pylint / pyright 配置。

### 9.5 与数值验收的关系

lint 只覆盖静态与格式层面，不参与第 5 节的 L0～L4 数值验收。它能拦住的是「会让对拍结果无法归因」的一类改动——例如 G2 拦截的实现漂移、G3 拦截的编译开关错误、G4 拦截的运行配方漂移。改动推理代码后，仍须按第 5 节跑 L2/L4，改动权重后须按 `quantization/README.md` 的验收快照复核。`quantization/run_tests.sh` 的快速单元测试（结构、策略、并行一致性）同样只是开发期定位工具，通过与否不改变产物验收结论。
