# VoxCPM1.5 端侧性能与验收

截至 2026-12-22，常规部署使用 **[GPTQ149-A12](../quantization/q8-gptq-refine-results.md)**，三个影子开关全关，已通过主机与 QCS8550 L4。QCS8550 上与 R0 输出逐字节一致的最快已测配置为 **P-smoke + P1-A**，短句和长句 RTF 分别为 **1.110489、1.070258**，均未达到实时。SM6650 复测以旧部署 `dit_fsq_lm10` 完成：常规配置 **9.839279 / 9.598309**，显式开启 DiT 九列 `f16` 内核并叠加 A4 后为 **2.218247 / 2.132443**，全部 WAV 与 R0 逐字节一致，仍未达到实时；A12 的 SM6650 验收待做。两端语音质量均待实测。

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
| 常规部署 L4 | 通过，首帧 mu cos 0.999335，129 帧正常停止 | 旧部署 `dit_fsq_lm10` 通过，首帧 mu cos 0.999301，128 帧正常停止（[12-22](#sm6650-复测2026-12-22)）；A12 待验 |
| 默认 `q4_0` 在役影子 L4 | 未通过，0.998910 < 0.999 | 未测，设备未部署默认 `q4_0` |
| P-smoke + P1-A 的 L2 与 142 帧开环 | dump、CSV、F32 与 R0 逐字节一致 | 不适用，未部署 P-smoke。`dit_fsq_lm10` 九列 `off` 与 `f16` 的 142 帧开环 CSV 逐字节一致 |
| P-smoke + P1-A 的 L4 | cond0 最大误差 0，首帧 mu cos 0.999239，128 帧正常停止 | 不适用。`dit_fsq_lm10` 的 A4、AB、P1-A、九列 `f16`、A4+f16 六组 L4 均通过，cond0 最大误差 0，WAV 与 R0 一致 |
| 流式合成与内核 | 5 种矩阵形状、21 处状态、49,392 个 F32 样本逐位一致 | 修复乘加收缩后，4 种聚合、21 处状态、49,392 个 F32 样本逐位一致，Q8 Lane 开、关各验一次 |
| 输出一致性 | AB 与 P1-A 共 20 份计时 WAV 均与 R0 逐字节一致 | 27 份计时 WAV 均与同句 R0 逐字节一致 |
| 内容准确度 CER / WER（%） | 待测 | 待测 |
| 音色相似度 SIM（×100） | 待测 | 待测 |
| 音质 DNSMOS | 待测 | 待测 |

[质量评测](../eval/README.md)使用常规部署模型和原速音频。换板、重建或更换影子配置后，须通过同配置 L4 再测速。

## 整机性能

表中双值依次为**短句 / 长句**。QCS8550 的常规部署仅有旧构建的三轮短句记录，九列内核回退 ggml；SM6650 的三行取 2026-12-22 同一构建三轮中位数，见[SM6650 复测](#sm6650-复测2026-12-22)。P-smoke 各组取五轮中位数，只有最后两行使用同一构建交错对比。

| 配置与 RTF | QCS8550 | SM6650 |
|---|---:|---:|
| [常规部署](architecture.md#74-qcs8550-复测记录voxcpm152026-12-20)（12-20） | 6.106 / 待测 | 9.839279 / 9.598309 |
| 常规部署 + 九列 `f16`（SM6650 12-22） | 未测 | 2.536036 / 2.302113 |
| 常规部署 + A4 + 九列 `f16`（SM6650 12-22） | 未测 | **2.218247 / 2.132443** |
| [P-smoke · R0 九列双内核](#p0-性能基线) | 1.409678 / 1.294424 | 不适用 |
| [P-smoke · P0 AB 原基线](#p0-性能基线) | 1.138300 / 1.095914 | 不适用 |
| P-smoke · AB 本次复测 | 1.138477 / 1.096657 | 不适用 |
| P-smoke · P1-A | **1.110489 / 1.070258** | 不适用 |

P1-A 相对本次 AB 的短句和长句分别节省 158 ms（2.46%）和 462 ms（2.41%）。转置卷积矩阵乘的短句独立画像从 24.92 降至 19.52 ms/帧。**DiT 仍占 Decode 的约 58%**。SM6650 未部署 P-smoke，常规部署在 Android 默认回退 ggml，DiT 占 decode 的 92%；九列 `f16` 使 decode 缩短 78%，叠加 A4 + 九列 `f16` 后 DiT 仍占 decode 的 65%。

### P1-A 耗时分解

QCS8550 列为 P-smoke + P1-A，SM6650 列为 `dit_fsq_lm10` + A4 + 九列 `f16`（两端各自最快且与 R0 逐字节一致的已测配置）。

| 中位轮指标（短句 / 长句） | QCS8550 | SM6650 |
|---|---:|---:|
| Prefill（ms） | 745 / 1182 | 817 / 1391 |
| Decode（ms） | 5524 / 17548 | 10854 / 35889 |
| 合计（ms） | 6269 / 18730 | 11671 / 37280 |
| 变速后音频（s） | 5.645261 / 17.500454 | 5.261361 / 17.498707 |
| 首块变速音频就绪（从 Prefill 开始，ms） | 1335.5 / 1774.3 | 2082.8 / 2665.3 |
| DiT（ms/帧） | 106.8 / 108.9 | 252.9 / 253.3 |
| BaseLM + ResidualLM（ms/次） | 26.5 / 27.5 | 50.0 / 51.4 |
| FeatEncoder（ms/次） | 15.4 / 15.7 | 15.7 / 15.7 |
| VAE Decoder（ms/帧） | 36.82 / 36.92 | 71.40 / 66.48 |

每帧生成一个 patch（4 个 latent 帧，44.1 kHz 下为 160 ms）。QCS8550 短句和长句生成 30 / 93 帧，双 LM 和 FeatEncoder 各执行 29 / 92 次；SM6650 为 28 / 93 帧，执行 27 / 92 次。

### P1-A 双 LM 单步重排（2026-12-22）

**P1-A 继续关闭 LM 影子。** [同精度重排实验](lm-repack-results.md)仅重排已有 Q8_0。三组均通过 L4，但两种重排都改变了逐帧 latent、停止位置和 WAV，语音质量未评测。下表为独立实验构建的五轮交错中位数，使用同批关闭组作对照。

| LM 范围 | 短句 RTF | 长句 RTF | 额外影子内存 | L4 帧数 |
|---|---:|---:|---:|---:|
| 关闭 | 1.113855 | 1.074144 | 0 | 128 |
| 仅 MLP | 1.116242 | 1.065229 | 280.5 MiB | 141 |
| 全部 | 1.100367 | 1.071565 | 335.2 MiB | 142 |

全范围重排时，短句同为 30 帧，双 LM 每步耗时从 26.5 降至 24.2 ms，整句 RTF 降低 1.21%。长句从 93 帧缩至 82 帧，RTF 降低 0.24%。

## SM6650 复测（2026-12-22）

SM6650P（Android 16），CPU5～7 为 Cortex-A720（MIDR `0xd81`，CPU0～3 为 Cortex-A520），最高频率 2.208、2.208、2.304 GHz，支持 dotprod、I8MM 和 FMLAL。NDK r27d 构建，`taskset e0`、三线程、performance，克隆音色、seed 42、10 步、tempo 0.85，每句三轮取 RTF 居中轮。短句 28 帧（QCS8550 为 30 帧），长句 93 帧，变速后分别为 5.261361 s 和 17.498707 s。九列行分配为 Android 默认 `off`，三个影子开关全关，B4、AB、P1-A 使用常规部署模型而非 P-smoke。

| 配置 | 句 | Prefill | Decode | 合计 | VAE 每帧 | 首块 | RTF |
|---|---|---:|---:|---:|---:|---:|---:|
| 常规部署 R0（九列 `off`） | 短 | 2480 | 49288 | 51768 | 71.35 | 7862 | 9.839279 |
| A4 | 短 | 818 | 49293 | 50111 | 71.46 | 6202 | 9.525672 |
| AB | 短 | 818 | 48758 | 49576 | 52.04 | 6103 | 9.422657 |
| P1-A | 短 | 819 | 48703 | 49521 | 49.50 | 6095 | 9.412203 |
| 九列 `f16` | 短 | 2478 | 10865 | 13343 | 71.35 | 3738 | 2.536036 |
| A4 + 九列 `f16` | 短 | 817 | 10854 | 11671 | 71.40 | 2083 | **2.218247** |
| 常规部署 R0（九列 `off`） | 长 | 4365 | 163593 | 167958 | 66.47 | 9745 | 9.598309 |
| 九列 `f16` | 长 | 4367 | 35917 | 40284 | 66.44 | 5629 | 2.302113 |
| A4 + 九列 `f16` | 长 | 1391 | 35889 | 37280 | 66.48 | 2665 | **2.132443** |

九列 `f16` 是 SM6650 上最大的收益来源：DiT 由 1625 降至 253 ms/帧，decode 缩短 78%，RTF 由 9.84 降至 2.54。A4 把 prefill 由 2.48 s 降至 0.82 s。B4 的 VAE 重排、历史分读与融合只节省约 1.2% 的 decode，P1-A 的 Q8 Lane 再省 0.1%，B4 单独未计时。A4 + 九列 `f16` 下 DiT 占 decode 的 65%，VAE 18%，双 LM 12%，FeatEncoder 4%，仍未达到实时。

### 数值验收与内核修复

- 七组均先通过同配置 L4：cond0 最大误差 0，首帧 mu cos 0.999301，128 帧正常停止。七组 L4 WAV 的 SHA-256 均为 `899946ac…`。27 份计时 WAV 均与同句 R0 逐字节一致。
- L2 通过，`lm_hidden` 为 3.49e-2（门槛 4.3e-2），格点翻转 0/144384。九列 `off` 与 `f16` 的 142 帧开环回放 CSV 逐字节一致（`c1e80401…`），frame0 为 1.0，平均 cos 0.999999842，最低 0.999987483（帧 21）。`dit-matmul9-test` 报告 `FMLAL=1 I8MM=1`、72 组逐位一致，`dit-row-split-test` 33713 项通过。
- 拉取 `c2fd4ce` 后，板上 `prefill-matmul-test`、`vae-repack-test` 和 `vae-stream-kernel-test` 首次运行失败：Q8_0 1024×128×16 三线程在 col 0 row 1 差 1 ulp，流式 PCM 首样本 `0x1.0a146ep-6` 对 `0x1.01c5d6p-6`。上一构建的 B4 与 AB WAV 因此与 R0 不逐位（max\|Δ\|=233/32768）。根因是 NDK clang 把 ggml `ggml_vec_dot_q8_0_q8_0` 中的 `vmlaq_n_f32`/`vmlaq_f32` 收缩为 FMLA，而兼容 SDOT 内核写成显式 `vmul`+`vadd`/`vfma` 并单独使用 `-ffp-contract=off`，始终不融合。QCS8550 的 GCC 构建中 `vmla` 本就不融合，所以差异只在 SM6650 暴露。
- 修复后兼容内核与 ggml 同用 `vmlaq` 内建函数并沿用编译器默认收缩（[D14](architecture.md#8-设计决策记录)）。三个测试在板上通过（含 `full` 形状与 Q8 Lane），`vae-stream-kernel-test` 在 Lane 开、关下均为 4 种聚合、21 处状态、49,392 个 F32 样本逐位一致，B4、AB、P1-A 的 L4 与计时 WAV 恢复逐位。主机 27 项回归和 lint 通过。修复后 QCS8550 未复测（`ssh qu` 不可达），按上述分析该平台的 ggml 与内核均不融合，数值应不变。
- 预设脚本 `profile.sh`、`run.sh`、`bench.sh` 只支持 `ssh qu`。SM6650 沿用[手动 ADB 流程](../inference/README.md#sm6650-部署与合成)，P0 与九列开关作为环境变量直接传给 `adb shell`，Android 默认不开启九列内核。

## 复测条件

- 两端均用 CPU5～7、3 线程、克隆音色、seed 42、10 步、tempo 0.85，串行测速关闭画像和 trace。RTF =（Prefill + Decode）÷ 变速后音频时长，排除加载、建图和预热。
- [QCS8550](../inference/README.md#p1-a-转置卷积复验) 使用 performance 和 `OMP_NUM_THREADS=3 taskset -c 5-7`。本次温度 33.3～45.5 °C。DiT 九列 all、行分配 auto，`cpu_q4 + mlp` 仅重排 21 个 Q8_0，LM 影子关闭，Prefill 使用 repack_only、音频后缀和四列 FMLAL。P1-A 在 AB 上仅增加 `VOXCPM_VAE_Q8_LANE=on`，默认关闭。日志与音频见 `assets/out/p1a/`。
- [SM6650](../inference/README.md#sm6650-部署与合成) 使用 NDK r27d 构建和 `OMP_NUM_THREADS=3 taskset e0`，测速时锁定 performance 并记录温度，结束后恢复 walt。本次热区 30.6～45.7 °C，电池 24～25 °C，三轮 RTF 差异均在 0.4% 以内。九列 `f16` 与 A4 均显式设置。日志与音频见 `inference/autoresearch/logs/sm6650-c2-*`，L2、L4 与内核测试日志见 `assets/out/*sm6650-c2fd4ce*`。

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

### SM6650 构建与对照产物 SHA-256（2026-12-22）

NDK r27d 构建，含兼容 SDOT 修复。L4 WAV 为七组共用的 R0 参考，开环 CSV 为九列 `off` 与 `f16` 共同输出。

> GGUF 为当时的在役文件名 `distill-unified-dit_fsq_lm10-f16-q4_0`，已按[模型变体](model-variants.md)迁移为 `cfg-k12_single_v1-dit_fsq_lm10`，内容与哈希不变。

```text
5131b33082726554c053c2ceda5bbca95658c84e3ad5021df6158c184a61f1bb  models/voxcpm1.5-0.5b-distill-unified-dit_fsq_lm10-f16-q4_0.gguf
03f82e5fe95beef480ab92df5f85bcdd5ee362eee8c7b0f4de9652262678b8bc  inference/build-android/examples/tts-bin
76533a27eadf916f4c5140e9c02b2a5d685fcb50637e94b232f8e2ef639702e4  inference/build-android/examples/voxcpm-prefill-forward
fd04e575c628b7a444fda7de74427302b42f95cb3e9b2b79a36d3f25ecae72e3  inference/build-android/examples/voxcpm-dit-replay
5b2062ed3d96b39e9339fd3c2be135dd670f4b7c4dba7150e1954731feddb97d  inference/build-android/examples/prefill-matmul-test
4ce26d21c44e38021094085ae542d7926cc6c64f8856643af2ee610e289aedcd  inference/build-android/examples/vae-repack-test
9404ee76158c15cf48e391c6f7915e38fbca51fe114cf4ee3526ba98f36c5909  inference/build-android/examples/vae-stream-kernel-test
056e591c5018082090d1a70bc7cfbcb054913aa56d444cb06e56e9bb21c9b925  inference/build-android/ggml/src/libggml.so
462fa628e1f3ef34727ff5b09f7bf193fe604c8f65732d836692a0f8ebd52171  inference/build-android/ggml/src/libggml-base.so
05d31ae440c85ae22f5863fb0b2c0434f4c6387b6272bd288e7a67a5358e2ba5  inference/build-android/ggml/src/libggml-cpu.so
899946ac5a1a3ea76792ad317bf2d0cf1dd80f00d968e641aee69f73f57371a9  assets/out/l4-sm6650-c2fd4ce-deploy.wav
c1e80401d826b6e157c51c861463e842f861d6cde4d214f93829192702151a61  assets/out/dit-sm6650-f16.csv
9132686a4b1c44adc812d36c60cbff5df01a256f2a3ae275ebe197276678569e  inference/autoresearch/logs/sm6650-c2-deploy-run1.wav
99a592c75ea76dc965a06d6c943deb3df6740d5f011da19ebc9c83044fec0893  inference/autoresearch/logs/sm6650-c2-deploy-long-run1.wav
```
