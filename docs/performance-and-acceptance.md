# VoxCPM1.5 端侧性能与验收

截至 2026-12-22，常规部署使用 **[GPTQ149-A12](../quantization/q8-gptq-refine-results.md)**，三个影子开关全关，已通过主机与 QCS8550 L4。QCS8550 上与 R0 输出逐字节一致的最快已测配置为 **P-smoke + P1-A**，短句和长句 RTF 分别为 **1.110489、1.070258**，均未达到实时。SM6650 已完成交叉编译，待上板。两端语音质量均待实测。

## 模型与主机验收

| 环节 | 结果 |
|---|---|
| [导出与 CFG 蒸馏](../model-export/README.md) | 官方六项对拍、学生单步和十步轨迹最大绝对误差均为 0，门槛为 `1e-6` |
| [默认量化](../quantization/README.md#验收快照) `q4_0` | L0 通过。L1 仅 13/15，`lm_hidden`、`seam_fsq` 超差。主机 L2 和默认配置 L4 未通过 |
| 常规部署 GPTQ149-A12（1,003.10 MiB） | L0、L1、主机 L2 和 L4 通过。首帧 mu cos 0.999386，126 帧正常停止 |
| 旧部署 `dit_fsq_lm10`（1,103.76 MiB） | L0、L1、主机 L2 和 L4 通过。首帧 mu cos 0.999373，141 帧正常停止 |
| [DiT 量化感知蒸馏](../dit-qat-distill/README.md) P-smoke `fsq_lm10`（1,025.01 MiB） | 40 步检查点，主机 L2、L4 通过，仅用于链路和性能验证 |
| [推理回归](../inference/unit-test-plan.md) | 主机 30 项 CTest 全部通过，含 3 项真实资产集成测试 |

## 端侧验收与质量

| 检查项 | QCS8550 · Ubuntu | SM6650 · Android |
|---|---|---|
| 常规部署 L4 | 通过，首帧 mu cos 0.999335，129 帧正常停止 | 待验 |
| 默认 `q4_0` 在役影子 L4 | 未通过，0.998910 < 0.999 | 待验 |
| P-smoke + P1-A 的 L2 与 142 帧开环 | dump、CSV、F32 与 R0 逐字节一致 | 待验 |
| P-smoke + P1-A 的 L4 | cond0 最大误差 0，首帧 mu cos 0.999239，128 帧正常停止 | 待验 |
| 流式合成与内核 | 5 种矩阵形状、21 处状态、49,392 个 F32 样本逐位一致 | 待验 |
| 输出一致性 | AB 与 P1-A 共 20 份计时 WAV 均与 R0 逐字节一致 | 待验 |
| 内容准确度 CER / WER（%） | 待测 | 待测 |
| 音色相似度 SIM（×100） | 待测 | 待测 |
| 音质 DNSMOS | 待测 | 待测 |

[质量评测](../eval/README.md)使用常规部署模型和原速音频。换板、重建或更换影子配置后，须通过同配置 L4 再测速。

## 整机性能

表中双值依次为**短句 / 长句**。常规部署仅有旧构建的三轮短句记录，九列内核回退 ggml。P-smoke 各组取五轮中位数，只有最后两行使用同一构建交错对比。

| 配置与 RTF | QCS8550 | SM6650 |
|---|---:|---:|
| [常规部署](architecture.md#74-qcs8550-复测记录voxcpm152026-12-20)（12-20） | 6.106 / 待测 | 待测 |
| [P-smoke · R0 九列双内核](#p0-性能基线) | 1.409678 / 1.294424 | 待测 |
| [P-smoke · P0 AB 原基线](#p0-性能基线) | 1.138300 / 1.095914 | 待测 |
| P-smoke · AB 本次复测 | 1.138477 / 1.096657 | 待测 |
| P-smoke · P1-A | **1.110489 / 1.070258** | 待测 |

P1-A 相对本次 AB 的短句和长句分别节省 158 ms（2.46%）和 462 ms（2.41%）。转置卷积矩阵乘的短句独立画像从 24.92 降至 19.52 ms/帧。**DiT 仍占 Decode 的约 58%**。

### P1-A 耗时分解

| 中位轮指标（短句 / 长句） | QCS8550 | SM6650 |
|---|---:|---:|
| Prefill（ms） | 745 / 1182 | 待测 |
| Decode（ms） | 5524 / 17548 | 待测 |
| 合计（ms） | 6269 / 18730 | 待测 |
| 变速后音频（s） | 5.645261 / 17.500454 | 待测 |
| 首块变速音频就绪（从 Prefill 开始，ms） | 1335.5 / 1774.3 | 待测 |
| DiT（ms/帧） | 106.8 / 108.9 | 待测 |
| BaseLM + ResidualLM（ms/次） | 26.5 / 27.5 | 待测 |
| FeatEncoder（ms/次） | 15.4 / 15.7 | 待测 |
| VAE Decoder（ms/帧） | 36.82 / 36.92 | 待测 |

每帧生成一个 patch（4 个 latent 帧，44.1 kHz 下为 160 ms）。短句和长句生成 30 / 93 帧，双 LM 和 FeatEncoder 各执行 29 / 92 次。

### P1-A 双 LM 单步重排（2026-12-22）

**P1-A 继续关闭 LM 影子。** [同精度重排实验](lm-repack-results.md)仅重排已有 Q8_0。三组均通过 L4，但两种重排都改变了逐帧 latent、停止位置和 WAV，语音质量未评测。下表为独立实验构建的五轮交错中位数，使用同批关闭组作对照。

| LM 范围 | 短句 RTF | 长句 RTF | 额外影子内存 | L4 帧数 |
|---|---:|---:|---:|---:|
| 关闭 | 1.113855 | 1.074144 | 0 | 128 |
| 仅 MLP | 1.116242 | 1.065229 | 280.5 MiB | 141 |
| 全部 | 1.100367 | 1.071565 | 335.2 MiB | 142 |

全范围重排时，短句同为 30 帧，双 LM 每步耗时从 26.5 降至 24.2 ms，整句 RTF 降低 1.21%。长句从 93 帧缩至 82 帧，RTF 降低 0.24%。

## 复测条件

- 两端均用 CPU5～7、3 线程、克隆音色、seed 42、10 步、tempo 0.85，串行测速关闭画像和 trace。RTF =（Prefill + Decode）÷ 变速后音频时长，排除加载、建图和预热。
- [QCS8550](../inference/README.md#p1-a-转置卷积复验) 使用 performance 和 `OMP_NUM_THREADS=3 taskset -c 5-7`。本次温度 33.3～45.5 °C。DiT 九列 all、行分配 auto，`cpu_q4 + mlp` 仅重排 21 个 Q8_0，LM 影子关闭，Prefill 使用 repack_only、音频后缀和四列 FMLAL。P1-A 在 AB 上仅增加 `VOXCPM_VAE_Q8_LANE=on`，默认关闭。日志与音频见 `assets/out/p1a/`。
- [SM6650](../inference/README.md#sm6650-部署与合成) 使用 `OMP_NUM_THREADS=3 taskset e0`，测速时锁定 performance 并记录温度，结束后恢复 walt。

## P0 性能基线

2026-12-22 选定 QCS8550 九列双内核 + P0 联合优化 **AB** 作为后续内核优化的比较基线。关闭 P0 的 **R0** 用于数值对照。换构建后按[板端复验步骤](../inference/README.md#p0-复验)重跑 R0、AB 和候选组，在同一构建下交错测速。P0 开关默认关闭。

### 复现配置与计时

2026-12-21 使用 P-smoke `fsq_lm10` 40 步检查点，按上节 QCS8550 绑核和克隆参数运行[板端脚本](../inference/scripts/p0_qcs8550.sh)，CFG 2.0，每 3 个 patch 聚合解码一次。各组使用九列 `all`、行分配 `auto`，LM 影子关闭，DiT 用 `cpu_q4 + mlp`，`q8_copy=21`，转精度计数全零。AB 同时开启两组优化，保持 `VOXCPM_VAE_Q8_LANE=off`。

- A4 在 Prefill 启用音频后缀、`repack_only` 和四列 FMLAL。
- B4 在 AudioVAE 启用全部重排、历史分读、逐点偏置与残差融合、转置卷积重叠相加与偏置融合。

CPU5～7 使用 performance，启动前频率分别为 2.8032、2.8032、3.1872 GHz，CPU 热区最高温度为 33.4～42.0 °C。[行分配检查](../inference/scripts/p0_split.awk)确认每轮 `pin_requested=1`，6 种形状均有加权边界和实测 `cpu=5,6,7`。短句和长句变速后分别为 5.645261 s 和 17.500454 s。下表取各组五轮 RTF 的中位轮，耗时单位为 ms。

| 组 | 句 | Prefill | Decode | 合计 | VAE 每帧 | 首块 | 峰值 RSS（MiB） | RTF |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| R0 | 短 | 1759 | 6199 | 7958 | 58.61 | 2456 | 1271 | 1.409678 |
| A4 | 短 | 745 | 6181 | 6926 | 58.48 | 1444 | 1311 | 1.226870 |
| B4 | 短 | 1760 | 5702 | 7462 | 42.20 | 2374 | 1273 | 1.321817 |
| AB | 短 | 747 | 5679 | 6426 | 42.13 | 1365 | 1313 | 1.138300 |
| R0 | 长 | 3088 | 19565 | 22653 | 58.97 | 3790 | 1296 | 1.294424 |
| A4 | 长 | 1181 | 19576 | 20757 | 58.94 | 1891 | 1311 | 1.186084 |
| B4 | 长 | 3093 | 18059 | 21152 | 42.39 | 3714 | 1298 | 1.208654 |
| AB | 长 | 1181 | 17998 | 19179 | 42.32 | 1801 | 1313 | 1.095914 |

12 月 22 日另做三轮短句复测，AB 中位数为 1.129797，R0 为 1.388598，单独记录。

### 数值验收

主机和 QCS8550 上，AB 与同平台 R0 的 L2 导出数据逐字节一致，L4 的 cond0 完全相同。主机首帧 mu cos 为 0.999373，139 帧停止。板端为 0.999239，128 帧停止。

板端四组均通过 L2、L4 和同源 DiT 开环。142 帧开环平均 cos 为 0.999898416，最低为 0.997251153（帧 13），CSV 和 F32 与 R0 逐字节一致。克隆短句和长句分别在 30、93 帧正常停止，逐帧 latent 哈希一致，40 份计时 WAV 与对应 R0 逐字节一致。结论仅覆盖已测输入，正式 QAT 权重仍需复验停止行为和语音质量。

### P0 构建与对照产物 SHA-256

最终构建、同源输入和对照输出如下。板端的 `assets/smoke.npz` 对应主机的 `assets/out/p0/smoke.npz`。日志、画像和音频保存在本地 `assets/out/p0/results/`。未融合实验另存于 `assets/out/p0/unfused/`。

```text
f16c163ac3cb6542b900b278a2566c03f42935374fa28a795ca36b29ae55a1fb  models/voxcpm1.5-0.5b-cfg-qat-P-smoke-fsq_lm10.gguf
12355b98cbfdf94b99062e8ec324bbda30efdbc0b1344ae3fc7df22a07e49b7e  inference/build-qcs8550/examples/tts-bin
124575c58d7fa4459b6467cf1b8cf2b1f8ebdc1c4699625f0c031e4d5d0fd33e  inference/build-qcs8550/examples/voxcpm-prefill-forward
e2e4034ee460c9f07a3f233f6f3f861cccb8609808b9812d7d3223332359dcf8  inference/build-qcs8550/examples/voxcpm-dit-replay
328b2ce6623bd5b3a3a1027514785449cef7e4449f80c694b0e0f1e0a51036b5  inference/build-qcs8550/ggml/src/libggml-base.so.0
97338f3b05fd490e831d1151c090d38de611446c55305eb47bff086e283aebfe  inference/build-qcs8550/ggml/src/libggml-cpu.so.0
4f8f7a9ef057469e21077d64548df6ffddf4808669b5fdab767c433e0fc2716f  inference/build-qcs8550/ggml/src/libggml.so.0
f92fd4b93fe0e98100fd4ad6d61458c0336cbf2d03cc5c1ad00400965723ce62  assets/smoke.npz
a0230ab6353cb3bf7fdff34f865b68a8d244341766251bd99f4bf5fba6ca3c51  assets/out/p0/results/R0/dump
2a626809b2d0cb910d324276c5af649fdbd2c9e9b9ddab768929ecf45258a366  assets/out/p0/results/R0/l4.wav
173550956503c1ea72fd7d2e7888e113313f05b207a698b996d44ae992964280  assets/out/p0/results/R0/short.wav
fbb0b57282f4f0791fa751ab6d35c4ed5c12fb95fbb5a02852f6fcde03f0dd8d  assets/out/p0/results/R0/long.wav
290cab0d9a64ac982e72499c73b25ed44f853dbc263c7bfca3145d2dbafc9cf4  assets/out/p0/results/R0/open.f32
de9546050c673b1e71395d86300f757f6c04b17c850d9997a5c5a4e1a0620811  assets/out/p0/results/R0/open.csv
```
