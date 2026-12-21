# VoxCPM1.5 inference 单元测试补充方案

2026-12-21 · 设计稿 · 适用目录 `inference/`

第一批先测参考音色布局、生成控制和流式 VAE 尾包。三者均可使用人工数据，能在加载模型前发现 每个 patch 的 4 帧数据中存在的转置、越界和截断错误。第二批用小型 ggml 图验证跨图状态与数值行为。

## 1. 现状与目标

本文记录测试设计。实际注册的用例和标签以 CMakeLists.txt 为准。

| 已注册的 CTest | 已覆盖 | 优先补充 |
|---|---|---|
| `tts-cli`、`qc-env` | 参数及影子开关 | 参数进入引擎后的长度限制与停止行为 |
| `f16-qo`、`seq-qc`、`dit-qc` | F16 优化及影子选择，含蒸馏版 21 个 Q8_0 槽位 | 模型配置、派生资源生命周期 |
| `dit-matmul9`、`dit-row-split` | 九列内核、行分配和 ggml 回退 | 端侧逐位一致性 |
| `timestretch`、`vae-pipeline` | 含 44.1 kHz 的变速、异步队列所有权及异常传播 | VAE 输入内容、历史衔接及有效采样数 |

[pcm_sink_test.cpp](tests/pcm_sink_test.cpp) 已有构建目标，尚未注册到 CTest。它需要真实模型及推理参数，安排在集成层。测试范围遵循[架构与运行时约束](../docs/architecture.md)和[推理 README](README.md)。

## 2. 第一批 · P0 · 无模型单元测试

### 2.1 参考音色和 Prefill 输入

新增 `tests/prompt_feat_test.cpp`，覆盖 [TtsEngine 的特征读取、输入拼接与首帧切片](tts/tts_engine.cpp#L706)。

用 `value(t,p,c) = 10000*t + 100*p + c` 标记 patch、帧和通道。分别构造 C-order 和 Fortran-order 缓冲区，用逻辑索引计算期望值，逐元素核对。失败时打印三个索引和实际值。

| 输入或场景 | 断言 |
|---|---|
| 两种存储顺序的 `[3,4,64]` | 归一化后逐元素相同，且分别符合标记值 |
| `[2,4,64]` | 最短合法输入，两个 patch 均进入预热 |
| `[1,4,64]`、`[3,2,64]`、错误通道数或维数 | 在切片前拒绝 |
| 文本段长度 L，音频段长度 A | 总长 L+A，文本以 audio_start 结尾，音频段 token 为零，文本段特征为零 |
| 两段交界处 | 文本 mask 从 1 切到 0，音频 mask 从 0 切到 1，每个位置之和为 1 |
| 首帧 cond 与预热 | cond 为最后一个 patch，预热按时间顺序取最后两个 patch |
| 长度恰好达到、超过 prefill 或 KV 上限 | 分别验证边界可接受及超限拒绝，避免越界写入 |

### 2.2 AR 长度和停止控制

新增 `tests/ar_control_test.cpp`，对应[容量计算](tts/tts_engine.cpp#L1090)、[尾块标记与停止判断](tts/tts_engine.cpp#L1342)。

生成上限取目标 token 数乘 6 加 10、max_len、剩余 KV 容量三者的最小值。正数 max_frames 进一步限制上限。参考转写只影响前缀占用，不加入目标 token 数。

| 目标 token 数 | max_len | 剩余 KV | max_frames | 期望生成上限 |
|---:|---:|---:|---:|---:|
| 5 | 100 | 80 | 0 | 40 |
| 5 | 32 | 80 | 0 | 32 |
| 5 | 100 | 80 | 7 | 7 |
| 5 | 100 | 1 | 7 | 1 |
| 5 | 100 | 0 | 0 | 0 |

- BaseLM 和 ResidualLM 的容量相同，均能容纳前缀和允许生成的全部位置。
- 以零为起点，上一轮预测停止时，`i == min_len` 继续，`i == min_len + 1` 停止。两个 stop logits 相等时继续。
- 先提交当前 patch 再停止。分别构造自然停止、达到上限、两者同时发生，检查整块标记与不足一块的排空路径，确保最后一个 patch 恰好输出一次。

### 2.3 流式 VAE 历史帧和尾包

新增 `tests/vae_stream_layout_test.cpp`，对应[预热图与稳态图](tts/tts_engine.cpp#L898)及 [z 拼接](tts/tts_engine.cpp#L938)。

默认每批 3 个 patch，每个 patch 有 4 个 latent 帧，每帧 64 个通道。稳态 z 按通道存储，每通道 18 列，前 6 列保留历史。测试用递增帧号并编码通道号，从完整时间序列独立截取期望值。

| 场景 | 每通道期望布局 | 未变速有效采样数 |
|---|---|---:|
| 预热 | 最后两个参考 patch，共 8 帧 | 0 |
| 整批 | 6 帧历史 + 12 帧新区 | 21168 |
| 尾包 1 个 patch | 6 帧历史 + 4 帧新区 + 8 帧零 | 7056 |
| 尾包 2 个 patch | 6 帧历史 + 8 帧新区 + 4 帧零 | 14112 |

例如参考帧编号为 1～8，生成帧为 9～24。第一整批应得到 3～20，尾包应得到 15～20 的历史、21～24 的新区和 8 个零。该用例能发现历史区错取整 patch 的问题。

参数化覆盖 `vae_decode_every=1/2/3/4`。单元层验证布局和应裁剪长度，集成层验证实际 PCM。特别复测 N=1 时的预热图与稳态图切换，防止重新分配 arena 后仍访问旧地址。

## 3. 第二批 · P0 为主 · CPU 小图测试

### 3.1 KV Cache 与静态图复用（P0）

新增 `tests/kv_cache_test.cpp`，调用 [llama-graph.cpp](src/models/llama-graph.cpp) 的生产建图逻辑，选择满足 flash_attn_ext 约束的小尺寸 GQA，查询头数大于 KV 头数。

1. 初始化后检查 K、V 全零。执行前缀长度 T 的 prefill，核对两个缓存只有 [0,T) 被写入。
2. 释放 prefill 计算内存并复用 arena，复查持久 KV。交替执行 BaseLM 和 ResidualLM，确认各自缓存互不覆盖。
3. 同一张 step 图依次写 T、T+1 和最后一个合法位置。每次对比写入前后快照，检查其他槽位不变。越界输入在调用 ggml 前拒绝。
4. 在独立用例中将未来槽位填入有限的非零哨兵值，与零填充结果比较，验证前缀 mask。初始化清零另行验证。
5. 使用相同权重和输入，对比完整因果序列与 prefill 后逐步执行的对应位置输出。逐步报告最大误差、头号和位置。

保持静态图在循环外构建，输入写入后立即执行本图。KV 放在模型持久缓冲区。共享 arena 的两个模型不得交错填入图输入。

### 3.2 FSQ 数值行为（P0）

新增 `tests/fsq_test.cpp`，覆盖 [BaseLMModel::apply_fsq](src/base-lm.cpp#L398)。用单位投影或可手算的稀疏投影隔离量化与前后投影。

- 标量参考为 `rint(tanh(x) * 9) / 9`，默认舍入模式下半整数取偶。避免使用半整数远离零的 `std::round`。
- 覆盖零、正负饱和、正负对称、量化分界两侧。半整数规则单独在舍入输入上验证，避免将反双曲函数的浮点误差误判为舍入错误。
- 仅对量化中间值检查 [-1,1] 和 1/9 网格。输出投影后按已知权重及偏置另算期望值。
- 对相同隐藏向量比较批量和单步结果。该测试用于定位 FSQ 实现问题，无法单独解释上游量化引起的 seam_fsq 超差。

### 3.3 CFM 与 Euler（P1）

新增 `tests/cfm_test.cpp`，从 [compute_t_span](src/unified-cfm.cpp#L787) 开始。

- 对 1、4、10、20 步检查时间点数量、起点约 1、终点约 0。sway 为零时等距，默认参数下单调递减。
- 以恒定速度场核对 Euler 更新方向和最终解析解，零速度时输出应保持不变。
- 官方 CFG 使用两组不同的正负向量，手算每个 batch 的缩放系数，再改变其中一组，确认另一组不受影响。负向量全零时输出应有限。
- 蒸馏配置检查单分支、cfg_value 为 2.0、dt 嵌入输入为零。区分嵌入输入和 Euler 实际步长。

## 4. 第三批 · P1 · 输入、加载与配置

| 建议文件 | 主要用例 |
|---|---|
| `tokenizer_test.cpp` | 小词表覆盖中文拆字、中英混排、标点、空串、未知字符、特殊 token，核对不加 BOS 和目标文本单独计数 |
| `model_config_test.cpp` | 用 1.5 配置推导 44100 Hz、hop 1764、每 patch 7056 个采样，拒绝 manifest 冲突、通道不匹配及双 LM 容量不一致 |
| `weight_store_test.cpp` | 临时小 GGUF 覆盖缺失张量、类型与形状检查、多个模型共享权重及释放顺序 |
| `io_utils_test.cpp` | 最小 NPY/NPZ 的 C/F 顺序、缺少数组、截断文件、PCM16 WAV 头及有效数据长度 |

模型参数从测试夹具传入，通用运行时仍从 GGUF 读取。对会终止进程的错误路径，优先测可返回错误的校验函数，必要时用子进程核对退出码和诊断信息。

## 5. 第四批 · P1 · 后端与集成

- 新增 `backend_test.cpp`，在同一 CPU arena 上交替运行大小不同的静态图，验证一次预留后的重复执行和持久数据完整性。单独运行 ASan/UBSan 构建检查越界和悬垂访问。
- 用 [dit_matmul9_test.cpp](tests/dit_matmul9_test.cpp) 检查蒸馏九列 F16、Q8_0 的计算结果，以及官方双分支 2×9 和不连续输入的回退路径，保留 ggml 数值基线。
- 复用 `pcm-sink-test` 验证串行与并行 VAE、回调取消和异常、PCM 与 WAV 一致性。使用固定同源输入，分别设置生成上限 1、2、3、4、7，按实际生成 patch 数核对未变速样本总数。常规合成和 L4 仍使用 `tts-bin`。
- 集成测试显式提供参考音色和转写。使用 FP16 或保留 F16 的候选时，默认显式关闭三个 QC 开关。设备影子配置按[推理 README](README.md)执行，同配置复验 L4 和蒸馏开环。主机无法验证 I8MM 实际派生。

## 6. 实施方式与验收

沿用 C++、CMake 和 CTest。建议在 `tts/` 中提取 `prompt_layout.h`、`ar_control.h`、`vae_stream_layout.h`，让生产路径和测试共用同一实现。只提取数据变换及判定逻辑，保留引擎的资源所有权、建图和执行顺序。用 `tests/test_utils.h` 统一失败诊断，确保 Release 构建也执行断言。

| 拟用标签 | 依赖与执行时机 |
|---|---|
| `unit` | 不依赖模型，日常运行 |
| `graph` | ggml CPU 小图，日常运行 |
| `integration` | 指定 GGUF、分词器、参考音色和转写，推理链路修改后运行 |
| `regression` | 同源完整 mock 和 captures，执行 L2、L4、蒸馏开环 |
| `device` | QCS8550 或 SM6650，验证设备数值、内核及影子派生 |

在 [CMakeLists.txt](CMakeLists.txt#L173) 的测试区注册目标。依赖外部资产或设备的测试建议显式启用，避免普通 CTest 自动发起设备任务。显式启用后缺少资产应报告具体缺项。

当前可运行的基线命令如下，在 `inference/` 下执行。

```bash
cmake -S . -B build-host -DCMAKE_BUILD_TYPE=Release -DVOXCPM_BUILD_TESTS=ON
cmake --build build-host -j"$(nproc)"
ctest --test-dir build-host --output-on-failure
```

完成标签注册后，按层运行并阻止空测试集误报通过。

```bash
ctest --test-dir build-host -L '^(unit|graph)$' --no-tests=error --output-on-failure
ctest --test-dir build-host -L '^integration$' --no-tests=error --output-on-failure
```

### 完成标准

- [ ] 第一批通过布局逐元素比较、边界表和末帧恰好输出一次的检查。
- [ ] 第二批通过缓存快照、完整序列与逐步执行对照、FSQ 和 CFM 独立参考验证。
- [ ] 第三批覆盖合法与异常输入，临时夹具可重复创建和清理。
- [ ] 第四批通过多图切换、尾包和 PCM 集成检查，设备结果单独记录。
- [ ] 原有 10 项保持通过。无模型测试目标约 10 秒，耗时用于观察开发反馈速度。
- [ ] 离散数据和复制布局精确比较。浮点容差按算子精度和独立参考预先确定，记录校准依据，禁止按失败结果倒调。
- [ ] 修改推理实现后执行仓库 lint 和规定的数值验收。默认 Q4_0 的 L4 尚未达标，单元测试通过不改变现有验收结论。
