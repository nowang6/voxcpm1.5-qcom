# M1 实施计划｜纯 CPU 等精度流式推理引擎定型

版本 2.0 · 2026-12-23 · QCS8550 Linux 与 SM6650 Android

**预计 10～15 个工作日。** 以 P1-D 作为本阶段 CPU 内核优化的收官版本，冻结 CFG-QAT P-full + A12 和 10 步生成。M1 集中解决双端部署、流式内存和执行可靠性。RTF 只用于观察性能回退，不设结项数值。

## 1. 排期与范围

| 阶段 | 工期 | 完成时交付 |
|---|---:|---|
| M1-A 双端基线 | 2～3 天 | 正式模型参考、AB 与 P1-D 验收矩阵，锁定配对样本 |
| M1-B 内存有界化 | 3～4 天 | 有界 latent 历史、纯 PCM 输出、临时缓冲复用及增长曲线 |
| M1-C 流式可靠性 | 2～3 天 | 同进程测试入口、异常恢复和连续请求对照 |
| M1-D 部署固化 | 1～2 天 | 两板固定预设、能力检查、显式回退和生效日志 |
| M1-E 回归与签收 | 2～3 天 | 双端回归、压力记录、困难集评分、部署及回退记录 |

按一名工程师、两块板可用、主机评分环境就绪估算，假设 SM6650 无需大规模兼容性重写。按表顺序推进。M1-A 遇到板端阻塞时，可先在主机和已通过的板上做 M1-B/C，双端签收仍须补齐。M1-D 冻结候选后再跑 M1-E，同一设备的性能、压力和质量任务分时执行。

**移出 M1。** 取消 P1-E 末层裁剪、重复投影专项优化、固定音色缓存优化、AR/VAE 独立资源调度和通用硬件自动调优。保留现有并行路径的正确性验证。完整 1,124 条质量评测可在设备空闲时继续，不阻塞结项。

## 2. 起点与边界

| 已有证据 | 对 M1 的含义 |
|---|---|
| [P1-D 记录](docs/performance-and-acceptance.md)及本机 [验收清单](assets/out/profiles-W2qCWMRw/acceptance.txt) | QCS8550 的 R0、AB、P1-C、P1-D 已通过 L2、L4、同源开环、克隆、并行和线程切换。30 份计时 WAV 与 R0 一致，覆盖两条固定文本。P1-D 是首选候选，尚未替换默认部署。 |
| [推理测试](inference/unit-test-plan.md) | 已有九列 132 组、五列 48 组及 VAE、PCM、队列测试。复用这些测试，补充同进程压力、异常恢复和预设回退覆盖。 |
| [SM6650 记录](docs/performance-and-acceptance.md) | 在板通过的是旧模型 `dit_fsq_lm10`。P-full + A12 的 Android 编译结果不能替代 NDK r27d 实机验收。 |
| [推理引擎](inference/tts/tts_engine.cpp)与 [VAE 队列](inference/tts/vae_pipeline.h) | 已有静态图、双 KV、增量 VAE、有界队列和 PCM 回调。当前 `patches_`、`wav_out_` 会随输出增长，AR 循环仍构造临时向量。需区分推理工作集、诊断数据和用户要求保留的输出。 |
| [质量评测](eval/README.md) | 四份清单共 1,124 条，已有参考特征和说话人嵌入。正式模型的质量、异常停止和长时间热稳态仍缺实测。 |

**冻结项。** GGUF 为 `voxcpm1.5-0.5b-cfg-qat-P-full-fsq_mat19_gptq149_a12.gguf`，SHA-256 为 `ba2be68cf4c3db760de8796b68d6764decf6b097517a55d680bdedd470ddbab9`。固定分词器、CFG 单分支、CFG 值 2.0、10 步、44.1 kHz、每个 patch 4 个 latent 帧。保留 44 个 F16 矩阵，DiT 只允许重排第 1～7 层已有的 21 个 Q8_0 SwiGLU 矩阵。冻结停止规则、随机数消费顺序、量化舍入和归约语义。

**边界。** 少步蒸馏、改模型结构或精度、重新训练、运行时降精度和 NPU 卸载留给后续阶段。M1 不要求两种处理器之间的 WAV 逐位相同。板间分别建立参考，只在同板、同构建、同模型、同线程和同输入条件下比较优化与参考。

## 3. 实施步骤

### M1-A　冻结 P1-D，优先打通 SM6650

1. 归档 Git 版本、工作区差异、编译参数、程序及动态库摘要、GGUF、分词器、完整 mock、音色特征和转写。QCS8550 复用现有脚本，以同构建 R0 作数值对照，AB 作性能基线，P1-D 作候选。
2. SM6650 用 NDK r27d 和正式模型，仅跑 R0、AB、P1-D 三组。先记录本板 R0 的实际影子、九列和行分配开关，Android 不继承 Linux 默认值。对照时固定公共开关，显式传入九列模式和各组特性。三组名称描述实验配方，QCS8550 的 SSH 脚本只在 Linux 板使用。
3. R0 失败先检查模型、构建、输入和影子，必要时用三影子及九列全关定位。AB 失败拆分 Prefill 与 VAE，仅 P1-D 失败时先测 P1-B，再按结果补测 P1-A 或 P1-C。保留最小失败用例，不更换参考掩盖差异。未通过 L4 的配置不得用于合成和测速。
4. 从 zh、en、hard_zh、hard_en 各锁定 4 条，共 16 条，两板复用同一清单。覆盖多音色、长短句、数字和标点，记录 ID、转写、特征摘要及 seed。用少量样本先验证评分链路。

### M1-B　让稳态工作集有界

只审计 AR 循环、latent 历史、PCM 输出和 VAE 队列。先记录各缓冲容量、峰值和分配次数，再修改所有权，保留同输入前后对照。

复用 latent、curr_embed、FSQ 和 stop 等临时缓冲。将 `patches_` 改成有界历史，容量覆盖预热、6 帧因果历史和最大聚合块，入队任务持有自己的快照。默认每批 3 个 patch 时，稳态输入需要 6 + 12 帧，尾块只交付有效部分。校验 21 处 VAE 状态。保留整句 WAV、参考对拍和诊断能力，另提供纯 PCM 流式模式，按块累计峰值、能量和样本数，避免为统计保存全句。检查变速缓冲和逐帧统计数组是否也随时长增长。

**不变量。** WeightStore 持有权重，派生张量和 KV 进入持久 buffer，KV 先清零，禁止进入 arena。静态图在循环外构建，CPU gallocr 一次 reserve 后复用。BaseLM/ResidualLM 共用 arena，`tensor_set` 后紧接本图 compute。禁止跨文本复用依赖上下文的 KV。

验证时固定输入上限、KV 容量、聚合大小和队列深度，比较不同生成长度及重复请求。纯流式路径预热后不随已输出样本数扩容，不重复建图或扩大 arena。整句 WAV 和诊断模式单列，结合存活分配量与缓冲高水位判断增长。

### M1-C　验证流式执行与异常恢复

复用现有 [VaePipeline](inference/tts/vae_pipeline.cpp)。以串行为参考，在同一 CPU5～7 预算下验证并行、背压、预热借池和尾块借池。记录队列深度、峰值字节、等待时间、首块与相邻块间隔。分别注入慢消费者、队列满时取消、回调异常、尾块取消和连续请求。检查正常排空、取消后不再提交、线程可回收、下一句不串音。并行 wall、首块和背压单列，不能套用串行 decoder 口径。

补同进程重复请求测试入口。复用现有 PCM 与 VAE 测试，固定生成 1、2、3、4、7 个 patch，覆盖每批 1、2、3、5 个 patch 的状态对照。原速每个 patch 应交付 7,056 个采样点，变速后核对对应参考 PCM、任务序号和尾部 flush。取消或异常后立刻发起正常请求，输出须与独立运行一致。

### M1-D　固化板型预设与显式回退

- 每板交付一套首选配置和同模型回退配置。优先采用验证通过的 P1-D，若部分优化不兼容，可选本板已通过的 AB 或 R0，并记录未启用项。保留手动选择，默认部署变更另行决定。原版 `a12` 是另一模型，不作透明回退。
- 复用[预设声明](inference/scripts/profile.sh)和现有设备入口。检查模型布局、FMLAL、I8MM、DotProd、可用核和线程数。记录请求值、生效值、命中次数和回退原因。显式指定但未命中时，验收失败，禁止把回退路径当作候选结果。
- DiT 重排须为 `q8_copy=21` 且转精度计数全零。QCS8550 的 `auto` 须确认 `pin_requested=1`、六种形状定稿、边界和 CPU5～7 实测映射。Android 默认九列及行分配均关闭，按实际模式检查均分或加权。两端按 [D14、D15](docs/architecture.md#8-设计决策记录) 分别跑原生内核逐位测试。

### M1-E　完成最小回归矩阵

| 项目 | 执行范围 | 通过依据 |
|---|---|---|
| 双端数值 | 每板最终构建复验参考和候选，执行下节数值门槛及 16 条配对回归 | 同板 L2 导出、开环 CSV/F32、逐帧 latent 哈希、停止位置和相应 WAV 一致，保留失败样本和首个差异 |
| 生命周期 | 每板同进程连续 30 次请求，另跑 1 小时混合长短句，覆盖取消和异常恢复 | 无崩溃、死锁、丢块、串音或未解释增长，记录线程、FD、队列、缓冲容量、温度和频率。反复启动 CLI 不能替代同进程测试 |
| 质量抽检 | SM6650 最终候选按原速跑全部 hard_zh 60 条和 hard_en 64 条，主机在 `eval/` 用 `eval_all.sh` 计算 CER/WER、SIM、DNSMOS | 124 条逐条可追溯，报告成功、失败、静音、漏读、重复及超限。固定 seed 原结果保留，重试单列。新增异常须定位解决，存量模型问题单列。结果仅代表困难集 |
| 部署演练 | 每板从独立空目录部署一次，显式回退一次 | 程序与库摘要匹配，回退输出与冻结参考一致 |

## 4. 执行与验收口径

**每次改动。** 先运行主机单元、图和集成测试，再做同源主机 L2/L4。更换板型、构建或开关组合后，先在目标设备通过同配置 L4。修改 DiT 还要执行[专项验收](docs/quantization-qa.md#67-cfg-单分支-dit-专项验收)。使用完整 `assets/mock/` 及 captures，性能组用 `assets/mock/references/cfg-qat/P-full/dit.npz` 的 QAT 学生同源参考，与 deploy 的 QAT 教师参考分开记录。L2 退出码为 0，L4 要求 cond0 一致、frame0 mu cos ≥ 0.999、stop 正常。当前 QCS8550 的 136 帧停止是回归观测值，不套用到其他录制或平台。

从仓库根目录启动现有回归。先按[推理 README](inference/README.md) 准备模型、工具链和两端环境。以下是 QCS8550 入口，脚本自动加入 R0 数值对照。只做验收时用 verify，交错测速时直接用 bench，二选一。

```bash
set -euo pipefail
bash scripts/lint.sh --all
cd inference
bash run_tests.sh --all
cmake -B build-qcs8550 -DCMAKE_BUILD_TYPE=Release -DVOXCPM_BUILD_TESTS=ON \
  -DCMAKE_SYSTEM_NAME=Linux -DCMAKE_SYSTEM_PROCESSOR=aarch64 \
  -DCMAKE_C_COMPILER=aarch64-linux-gnu-gcc -DCMAKE_CXX_COMPILER=aarch64-linux-gnu-g++ \
  -DGGML_CPU_ARM_ARCH=armv8.6-a+dotprod+i8mm
cmake --build build-qcs8550 --parallel
bash scripts/profile.sh --list
# bash scripts/verify.sh --profiles AB,P1D
# 板端 CPU5～7 已设为 performance 后运行。bench 会重新验收并自动加入 R0 数值对照。
bash scripts/bench.sh --profiles AB,P1D --rounds 5
```

- **合成与基准。** 使用 `tts-bin` 克隆音色，端侧固定 CPU、3 线程、`OMP_NUM_THREADS=3`。QCS8550 用 `taskset -c 5-7`，SM6650 用 `taskset e0`。固定性能文本用 `zero_shot_prompt_feat.npz` 和配套转写，原始 mock 只用于对拍。性能固定 `--timesteps 10 --enable-time-stretch --tempo 0.85`，按变速后时长计算，单列加载、建图、预热。记录板型、绑核、线程、Prefill、Decode、合计、输出时长和 RTF，取回 WAV 和日志。画像单跑。
- **Android。** 按 [SM6650 部署与合成](inference/README.md#sm6650-部署与合成) 部署完整同构建程序及库。性能测试使用 performance，监测温度并在退出时恢复 walt。质量评测用 `eval/scripts/device_eval.sh`，仅适用于 SM6650，固定 `--seed 42 --timesteps 10 --cfg 2.0 --disable-time-stretch`，逐条使用清单对应的音色和转写。执行前检查批量脚本生效开关与候选一致。Python 只在相应子工程先 `source .venv/bin/activate` 后使用。
- **归档。** 沿用 `assets/out/profiles-XXXXXXXX/` 的原始结果，不覆盖失败轮次。新增 M1 索引，按“平台 / 构建 / 预设 / 用例”关联配置、摘要、音频、帧哈希、资源曲线、评分和结论。每个验收项记录负责人、运行命令、证据路径、通过或阻塞原因。仓库提交脚本和摘要，原始音频与大日志留在产物目录。

## 5. 结项清单

- [ ] **双端可用**　QCS8550 和 SM6650 均有正式模型的实机验收记录、可用配置和已知限制。
- [ ] **数值可信**　同板逐位对照和 16 条配对回归通过，124 条困难样本抽检完成，无未解决的引擎新增差异。
- [ ] **内存有界**　纯流式工作集有明确容量上界，持续运行记录支持这一结论。
- [ ] **执行可靠**　两板均通过连续请求、压力、背压、取消、异常恢复和尾块测试。
- [ ] **可复现部署**　两板完成干净部署与显式回退，复测脚本、配置摘要、日志和证据索引齐全。

五项全部通过后冻结 M1。缺少某板实测时仅报告已验证范围。冻结后若改动影响输出或调度，重跑受影响平台的相关验收。完整质量评测、长期热稳态与后续模型优化单独跟踪。
