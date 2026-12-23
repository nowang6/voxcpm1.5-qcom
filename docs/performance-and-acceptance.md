# VoxCPM1.5 端侧性能与验收

截至 2026-12-23，**P-full + A12** 已通过主机、QCS8550 和 SM6650 验收。QCS8550 使用 P1-D，短句和长句五轮 RTF 中位数为 **0.9874 / 0.9321**。SM6650 本轮显式启用九列 `all`，Android 默认仍为 `off`。旧部署的 RTF 不能外推到新模型。详见[双板流式推理验收](#双板流式推理验收)。

## 模型与主机验收

| 环节 | 结果 |
|---|---|
| [导出与 CFG 蒸馏](../model-export/README.md) | 官方六项对拍、学生单步和十步轨迹最大绝对误差均为 0，门槛为 `1e-6` |
| [默认量化](../quantization/README.md#验收快照) `q4_0` | L0 通过。L1 仅 13/15，`lm_hidden`、`seam_fsq` 超差。主机 L2 和默认配置 L4 未通过 |
| 默认 P-full + A12（924.35 MiB） | L0、L1、主机 L2 和 L4 通过。首帧 mu cos 0.999386，128 帧正常停止 |
| 回退 GPTQ149-A12（1,003.10 MiB） | L0、L1、主机 L2 和 L4 通过。首帧 mu cos 0.999386，126 帧正常停止 |
| 旧部署 `dit_fsq_lm10`（1,103.76 MiB） | L0、L1、主机 L2 和 L4 通过。首帧 mu cos 0.999373，141 帧正常停止 |
| [DiT 量化感知蒸馏](../dit-qat-distill/README.md) P-smoke `fsq_lm10`（1,025.01 MiB） | 40 步检查点，已退役，仅保留历史数据 |
| [推理回归](../inference/unit-test-plan.md) | 主机 31 项 CTest 全部通过，含 3 项真实资产集成测试 |

## 端侧验收与质量

| 检查项 | QCS8550 · Ubuntu | SM6650 · Android |
|---|---|---|
| 常规部署 L4 | 通过，首帧 mu cos 0.999335，136 帧正常停止，重排 21 个 Q8_0，零转精度 | 旧部署 `dit_fsq_lm10` 通过，首帧 mu cos 0.999301，128 帧正常停止（[12-22](#sm6650-复测2026-12-22)）；P-full + A12 首帧 mu cos 0.999489，153 帧正常停止 |
| 默认 `q4_0` 在役影子 L4 | 未通过，0.998910 < 0.999 | 未测，设备未部署默认 `q4_0` |
| P-full + A12（AB、P1-A）的 L2 与 142 帧开环 | dump、CSV、F32 与 R0 逐字节一致 | AB、P1-D 与 R0 的 dump、CSV、F32 逐字节一致，P1-A 未测。`dit_fsq_lm10` 九列 `off` 与 `f16` 的 142 帧开环 CSV 逐字节一致 |
| P-full + A12（AB、P1-A）的 L4 | cond0 最大误差 0，首帧 mu cos 0.999335，136 帧正常停止 | AB、P1-D 与 R0 逐字节一致，P1-A 未测。`dit_fsq_lm10` 的 A4、AB、P1-A、九列 `f16`、A4+f16 六组 L4 均通过，cond0 最大误差 0，WAV 与 R0 一致 |
| 流式合成与内核 | 5 种矩阵形状、21 处状态、49,392 个 F32 样本逐位一致 | 修复乘加收缩后，4 种聚合、21 处状态、49,392 个 F32 样本逐位一致，Q8 Lane 开、关各验一次 |
| 输出一致性 | R0、AB 和 P1-A 共 30 份计时 WAV 均与 R0 逐字节一致 | 27 份计时 WAV 均与同句 R0 逐字节一致 |
| 内容准确度 CER / WER（%） | [16 条配对样本](#16-条配对结果) | [124 条困难集](#124-条困难集) |
| 音色相似度 SIM（×100） | [16 条配对样本](#16-条配对结果) | [124 条困难集](#124-条困难集) |
| 音质 DNSMOS | [16 条配对样本](#16-条配对结果) | [124 条困难集](#124-条困难集) |

[质量评测](../eval/README.md)使用常规部署模型和原速音频。换板、重建或更换影子配置后，须通过同配置 L4 再测速。

## 整机性能

表中双值依次为**短句 / 长句**。QCS8550 的旧部署仅有旧构建的三轮短句记录，九列内核回退 ggml；SM6650 的三行取 2026-12-22 同一构建三轮中位数，见[SM6650 复测](#sm6650-复测2026-12-22)。P-full + A12 的三组在同一构建下交错跑五轮，按 RTF 取中位轮。P-smoke 各组为历史五轮中位数，其中最后两行使用同一构建交错对比。

| 配置与 RTF | QCS8550 | SM6650 |
|---|---:|---:|
| [旧部署](architecture.md#74-qcs8550-复测记录voxcpm152026-12-20)（12-20） | 6.106 / 待测 | 9.839279 / 9.598309 |
| 旧部署 + 九列 `f16`（SM6650 12-22） | 未测 | 2.536036 / 2.302113 |
| 旧部署 + A4 + 九列 `f16`（SM6650 12-22） | 未测 | **2.218247 / 2.132443** |
| [P-full + A12 · R0（常规部署）](#p0-性能基线) | 1.329817 / 1.235056 | 待验 |
| P-full + A12 · AB（性能基线） | 1.129733 / 1.075367 | 待验 |
| P-full + A12 · P1-A | **1.101347 / 1.047340** | 待验 |
| [P-smoke · R0 九列双内核](#p0-性能基线) | 1.409678 / 1.294424 | 不适用 |
| [P-smoke · P0 AB 原基线](#p0-性能基线) | 1.138300 / 1.095914 | 不适用 |
| P-smoke · AB 本次复测 | 1.138477 / 1.096657 | 不适用 |
| P-smoke · P1-A | 1.110489 / 1.070258 | 不适用 |

在历史 P-smoke 实验中，P1-A 相对当时的 AB 的短句和长句分别节省 158 ms（2.46%）和 462 ms（2.41%）。转置卷积矩阵乘的短句独立画像从 24.92 降至 19.52 ms/帧。**DiT 仍占 Decode 的约 58%**。SM6650 未部署 P-smoke，常规部署在 Android 默认回退 ggml，DiT 占 decode 的 92%；九列 `f16` 使 decode 缩短 78%，叠加 A4 + 九列 `f16` 后 DiT 仍占 decode 的 65%。

### P1-A 耗时分解

QCS8550 列为 P-smoke + P1-A，SM6650 列为 `dit_fsq_lm10` + A4 + 九列 `f16`（历史实验，保留分项数据）。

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
| 旧部署 R0（九列 `off`） | 短 | 2480 | 49288 | 51768 | 71.35 | 7862 | 9.839279 |
| A4 | 短 | 818 | 49293 | 50111 | 71.46 | 6202 | 9.525672 |
| AB | 短 | 818 | 48758 | 49576 | 52.04 | 6103 | 9.422657 |
| P1-A | 短 | 819 | 48703 | 49521 | 49.50 | 6095 | 9.412203 |
| 九列 `f16` | 短 | 2478 | 10865 | 13343 | 71.35 | 3738 | 2.536036 |
| A4 + 九列 `f16` | 短 | 817 | 10854 | 11671 | 71.40 | 2083 | **2.218247** |
| 旧部署 R0（九列 `off`） | 长 | 4365 | 163593 | 167958 | 66.47 | 9745 | 9.598309 |
| 九列 `f16` | 长 | 4367 | 35917 | 40284 | 66.44 | 5629 | 2.302113 |
| A4 + 九列 `f16` | 长 | 1391 | 35889 | 37280 | 66.48 | 2665 | **2.132443** |

九列 `f16` 是 SM6650 上最大的收益来源：DiT 由 1625 降至 253 ms/帧，decode 缩短 78%，RTF 由 9.84 降至 2.54。A4 把 prefill 由 2.48 s 降至 0.82 s。B4 的 VAE 重排、历史分读与融合只节省约 1.2% 的 decode，P1-A 的 Q8 Lane 再省 0.1%，B4 单独未计时。A4 + 九列 `f16` 下 DiT 占 decode 的 65%，VAE 18%，双 LM 12%，FeatEncoder 4%，仍未达到实时。

### 数值验收与内核修复

- 七组均先通过同配置 L4：cond0 最大误差 0，首帧 mu cos 0.999301，128 帧正常停止。七组 L4 WAV 的 SHA-256 均为 `899946ac…`。27 份计时 WAV 均与同句 R0 逐字节一致。
- L2 通过，`lm_hidden` 为 3.49e-2（门槛 4.3e-2），格点翻转 0/144384。九列 `off` 与 `f16` 的 142 帧开环回放 CSV 逐字节一致（`c1e80401…`），frame0 为 1.0，平均 cos 0.999999842，最低 0.999987483（帧 21）。`dit-matmul9-test` 报告 `FMLAL=1 I8MM=1`、72 组逐位一致，`dit-row-split-test` 33713 项通过。
- 拉取 `c2fd4ce` 后，板上 `prefill-matmul-test`、`vae-repack-test` 和 `vae-stream-kernel-test` 首次运行失败：Q8_0 1024×128×16 三线程在 col 0 row 1 差 1 ulp，流式 PCM 首样本 `0x1.0a146ep-6` 对 `0x1.01c5d6p-6`。上一构建的 B4 与 AB WAV 因此与 R0 不逐位（max\|Δ\|=233/32768）。根因是 NDK clang 把 ggml `ggml_vec_dot_q8_0_q8_0` 中的 `vmlaq_n_f32`/`vmlaq_f32` 收缩为 FMLA，而兼容 SDOT 内核写成显式 `vmul`+`vadd`/`vfma` 并单独使用 `-ffp-contract=off`，始终不融合。QCS8550 的 GCC 构建中 `vmla` 本就不融合，所以差异只在 SM6650 暴露。
- 修复后兼容内核与 ggml 同用 `vmlaq` 内建函数并沿用编译器默认收缩（[D14](architecture.md#8-设计决策记录)）。三个测试在板上通过（含 `full` 形状与 Q8 Lane），`vae-stream-kernel-test` 在 Lane 开、关下均为 4 种聚合、21 处状态、49,392 个 F32 样本逐位一致，B4、AB、P1-A 的 L4 与计时 WAV 恢复逐位。主机 27 项回归和 lint 通过。修复后 QCS8550 未复测（`ssh qu` 不可达），按上述分析该平台的 ggml 与内核均不融合，数值应不变。
- 预设脚本 `profile.sh`、`run.sh`、`bench.sh` 只支持 `ssh qu`。SM6650 沿用[手动 ADB 流程](../inference/README.md#sm6650-部署与合成)，P0 与九列开关作为环境变量直接传给 `adb shell`，Android 默认不开启九列内核。

## P-full 部署候选（2026-12-22）

已选定 **P-full + GPTQ 上游 + DiT 影子** 为默认，短句 / 长句 RTF 为 1.318325 / 1.223987。普通 mat19 上游的 P-full 保留作对照。

第二阶段 DiT 量化感知蒸馏的完整训练产物 `runs/P-full/final`（28,620 步，仅权重 + lr 1e-7 + 固定块尺度 + `--select_path alt`），详见[第二阶段记录](../dit-qat-distill/README.md#09-p-full-完整训练与部署2026-12-22)。DiT 走默认 P 布局：第 1～7 层 SwiGLU 21 个矩阵 Q8_0，其余 44 个 F16，上游分组与在役 `dit_fsq_mat19` 一致（另有 GPTQ149-A12 编码变体）。板端条件：CPU5～7 performance、3 线程、克隆音色、seed 42、10 步、tempo 0.85，九列 `all`、行分配 `auto`。

第一轮四组交错各五轮（模型与影子随组变化，DiT 影子为 `VOXCPM_DIT_QC=cpu_q4` + `VOXCPM_DIT_QC_SCOPE=mlp`，派生 `q8_copy=21` 且转精度计数全 0）：

| 组 | 模型 | 影子 | 短句 RTF | 长句 RTF | 短句 decode ms | 长句 decode ms |
|---|---|---|---:|---:|---:|---:|
| P-full | `cfg-qat-P-full-fsq_mat19` | DiT 影子 | 1.324566 | 1.230054 | 5,896 | 18,968 |
| PTQ 对照 | `cfg-k12_single_v1-fsq_mat19_pdit` | DiT 影子 | 1.301857 | 1.241096 | 6,510 | 17,070 |
| P-full | `cfg-qat-P-full-fsq_mat19` | 三开关全关 | 2.113852 | 2.002342 | 9,821 | 32,346 |
| 原版 A12 | `cfg-k12_single_v1-dit_fsq_mat19_gptq149_a12` | 三开关全关 | 1.812484 | 1.758185 | 8,911 | 24,806 |

第二轮把 P-full 与其 GPTQ 上游变体配对重跑：

| 组 | 短句 RTF | 长句 RTF | 短句 decode ms | 长句 decode ms |
|---|---:|---:|---:|---:|
| P-full（mat19 上游）+ DiT 影子 | 1.316856 | 1.222716 | 5,859 | 18,855 |
| P-full（GPTQ 上游）+ DiT 影子 | 1.318325 | 1.223987 | 5,865 | 18,873 |

DiT 影子（21 个 Q8_0 矩阵重排到九列内核）是主要收益来源：P-full 短句 decode 由 9,821 ms 降到 5,896 ms，RTF 由 2.113852 降到 1.324566。GPTQ 上游与 mat19 上游的差异 0.1%，在轮间波动内（编码只改 Base LM 权重字节，不改类型与形状）。同一配置跨两轮会话差 0.6%（短句 1.324566 对 1.316856），P-full 与 PTQ 对照的 RTF 差异主要来自生成时长不同（短句 5.4478 s 对 6.0137 s），decode 项相差 9.6%，不构成 QAT 的耗时代价。与原版 A12 相比，P-full 短句 RTF 低 26.9%、长句低 30.0%，模型小 78.71 MiB。

本轮 40 次 + 20 次计时的 CPU 热区温度 27.7～41.6 °C，低于 45 °C 降频线。日志与音频在板端 `assets/out/pfull-20261222/`。

### 数值验收

- 主机与 QCS8550 的 L2 均 PASS（0 项 FAIL），L4 cond0 一致、stop=1。主机首帧 mu cos 0.999461（153 帧），QCS8550 0.999377（132 帧）；原版 A12 板端 0.999335 / 129 帧，与既有记录一致。
- 142 帧单分支 DiT 开环对冻结教师：板端 P-full mean 0.999943、min 0.998634（帧 16），同上游 PTQ 对照 0.999920、0.998126（帧 13）；主机 P-full 0.999934 / 0.996916（帧 23）对 PTQ 0.999899 / 0.996760。当前录制无 2026-12-20 的帧 13 灾难帧。
- 未测：多文本 CER/WER、SIM、DNSMOS、多音色克隆、停止行为分布、SM6650。

## P-full + A12 的 P1-A 验收（2026-12-22）

QCS8550 CPU5～7，performance 2.8032 / 2.8032 / 3.1872 GHz，3 线程，启动前 CPU 热区最高温 33.0～41.6 °C。固定 GPTQ149-A12 的 QAT 学生（GGUF SHA-256 `ba2be68cf4c3db760de8796b68d6764decf6b097517a55d680bdedd470ddbab9`），克隆音色、seed 42、10 步、CFG 2.0、tempo 0.85、串行 VAE 每 3 个 patch 解码。九列 all、行分配 auto，DiT 仅重排 21 个 Q8_0，LM 影子关。其余开关按下文 P0 基线，P1-A 在 AB 上开启 VAE Q8 Lane。五轮交错，列出 RTF 中位轮，耗时单位 ms。短句 27 个 patch、5.072880 s，长句 84 个 patch、15.805760 s。

| 组 | 句 | 轮 | Prefill | Decode | 合计 | VAE 每 patch | 首块变速音频 | RTF |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| R0 | 短 | 4 | 1324 | 5422 | 6746 | 58.92 | 2015 | 1.329817 |
| AB | 短 | 4 | 778 | 4953 | 5731 | 42.07 | 1383 | 1.129733 |
| P1-A | 短 | 5 | 779 | 4808 | 5587 | 36.71 | 1362 | 1.101347 |
| R0 | 长 | 2 | 2314 | 17207 | 19521 | 59.26 | 3010 | 1.235056 |
| AB | 长 | 5 | 1228 | 15769 | 16997 | 42.37 | 1841 | 1.075367 |
| P1-A | 长 | 4 | 1229 | 15325 | 16554 | 36.82 | 1817 | 1.047340 |

P1-A 比同批 R0 短句、长句分别节省 1159、2967 ms，比 AB 节省 144、443 ms。独立短句画像中，稳态转置卷积矩阵乘从 AB 的 24.73 降到 19.35 ms/patch。计入 Prefill 后距实时仍差 514、748 ms（短句 27 帧、变速后 5.072880 s，长句 84 帧、变速后 15.805760 s）。常规部署保留 R0 开关，性能基线切换到本轮 AB。

首次运行 AB 和 P1-A 的 latent 与 R0 相同，L4 WAV 均有差异。旧测试程序未与 tts-bin 同步重建。重建复现 GCC 11 单行点积偏差，按 [D15](architecture.md#8-设计决策记录) 修复后独立全量构建并从 R0 重跑。板端三组均通过 L2、L4、开环、克隆、并行和线程切换测试。L2 导出逐字节一致，cond0 完全一致，首帧 mu cos 0.999335，136 帧正常停止。对同源 QAT 学生的 142 帧开环 mean 0.999906401、min 0.997723222（帧 13），CSV 和 F32 逐字节一致。L4、长短句的逐帧 latent 哈希及 WAV 一致。30 份计时 WAV 与对应 R0 逐字节一致，六形状均加权并实测 CPU5～7。主机三组 L2 导出一致，R0、AB 的 L4 首帧 0.999386、128 帧停止且 WAV 一致，x86 缺 I8MM，P1-A 的 L4 仅在板端通过。未覆盖多文本质量或 SM6650。

性能预设与常规部署共用 `CFG_DEPLOY`。deploy 保留冻结 QAT 教师参考，R0、AB 和 P1-A 的开环参考使用 `assets/mock/references/cfg-qat/P-full/dit.npz`，按 mat19 清单检查 FMLAL 四种形状分别命中 4、2、9、4 次，转换 17 次。从仓库根目录执行 `bash inference/scripts/bench.sh --profiles R0,AB,P1A --rounds 5`。本机 `assets/out/pfull-p1a-171808/` 保存实际脚本、修复前记录、主机日志及板端结果，板端目录为 `~/code/voxcpm1.5-qcom/pfull-p1a-171808-fix/`。

迁移后另用仓库标准构建运行 `bash inference/scripts/verify.sh --profiles R0,AB,P1A`，验收记录在 `assets/out/profiles-OhLh12Xb/`。标准构建的 tts-bin 摘要为 `f6504fa0…`，计时构建为 `969e36ac…`。两次三组的 L2 转储、开环 CSV 和 F32、逐帧 latent 哈希，以及 L4、长短句、并行与线程切换 WAV 均逐字节一致。上表时间取自计时构建。P-smoke 部署文件已清理，历史实验的日志、音频和摘要保留。

## P1-B FeatEncoder 五列（2026-12-22）

QCS8550，P-full + GPTQ149-A12。与上节相同的克隆输入、10 步、tempo 0.85、串行解码、CPU5～7、3 线程、performance，启动前最高 CPU 热区温度 33.0～41.2 °C。以 R0 做数值对照，P1-A 和 P1-B 同构建交错各五轮。P1-B 仅增加 `VOXCPM_FEAT_MATMUL5=on`，默认关闭。表中取 RTF 中位轮，耗时单位 ms，FeatEncoder 为该轮每次调用均值。

| 组 | 句 | 轮 | Prefill | Decode | 合计 | FeatEncoder | 变速后时长（s） | RTF |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| P1-A | 短 | 4 | 777 | 4803 | 5580 | 15.6 | 5.072880 | 1.099967 |
| P1-B | 短 | 2 | 779 | 4653 | 5432 | 10.3 | 5.072880 | 1.070792 |
| P1-A | 长 | 5 | 1227 | 15321 | 16548 | 15.9 | 15.805760 | 1.046960 |
| P1-B | 长 | 2 | 1227 | 14845 | 16072 | 10.4 | 15.805760 | 1.016844 |

短句、长句各调用 26、83 次 FeatEncoder。P1-B 每次节省约 5.3、5.5 ms，整句 RTF 分别降低 2.65%、2.88%。长句五轮 RTF 为 1.016338～1.018300，中位轮距实时还差 266 ms。

板端三组 L2 导出、L4 及长短句逐帧 latent 和 WAV、同源 QAT 学生开环 CSV 与 F32 均逐字节一致。L4 cond0 完全一致，首帧 mu cos 0.999335，136 帧正常停止。142 帧开环平均 cos 0.999906401，最低 0.997723222（帧 13）。并行和线程切换通过。20 份计时 WAV 与对应 R0 逐字节一致，均通过六形状行分配检查，P1-B 每轮命中 56 个投影、32 个打包节点。板端五列 48 组、九列 72 组与 ggml 逐位一致，行分配测试通过。主机关闭 VAE Lane 验证回退，Android 只做交叉编译。

见[复验命令](../inference/README.md#p1-b-featencoder-五列复验)。本机 `assets/out/feat5-175226/` 保存板端脚本、主机日志、板端结果和音频。板端目录为 `~/code/voxcpm1.5-qcom/feat5-175226/`。

## P1-C DiT 九列 F16（2026-12-22）

QCS8550 上的 P-full + GPTQ149-A12，CPU5～7 performance（2.8032 / 2.8032 / 3.1872 GHz），CPU 后端 3 线程，启动前最高 CPU 热区温度 32.6～40.4 °C。沿用上节克隆长短句、seed 42、10 步、CFG 2.0、tempo 0.85 和串行 VAE。九列 all、行分配 auto，P1-C 在 P1-B 上增加 `VOXCPM_DIT_F16_PACK9=on`，默认关闭。R0 做数值对照，P1-B 与 P1-C 同构建交错各五轮。按 RTF 取中位轮，耗时单位 ms。

| 组 | 句 | 轮 | Prefill | Decode | 合计 | DiT 每 patch | 变速后时长（s） | RTF |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| P1-B | 短 | 2 | 777 | 4646 | 5423 | 106.9 | 5.072880 | 1.069018 |
| P1-C | 短 | 5 | 777 | 4553 | 5330 | 103.4 | 5.072880 | 1.050685 |
| P1-B | 长 | 4 | 1222 | 14809 | 16031 | 109.2 | 15.805760 | 1.014251 |
| P1-C | 长 | 1 | 1221 | 14509 | 15730 | 105.5 | 15.805760 | 0.995207 |

长句五轮 RTF 为 0.994321～0.997611，中位轮计算耗时比变速后音频短 75.76 ms。短句距实时仍差 257.12 ms。该口径不含加载、建图和预热，未验证长时间热稳态。独立短句画像中每次 DiT 前向的九列 F16 投影仍为 35 次，激活转换由 35 次减至 18 次。按 27 个 patch 摊销，转换由 5.01 降至 1.12 ms/patch，F16 矩阵乘由 49.27 降至 48.74 ms/patch。

九列原有 72 组和新增 48 组与 ggml 逐位一致。板端三组 L2 导出一致，L4 cond0 一致、首帧 mu cos 0.999335、136 帧正常停止。同源 QAT 学生 142 帧开环平均 cos 0.999906401，最低 0.997723222（帧 13），CSV 与 F32 逐字节一致。L4 和克隆长短句的逐帧 latent 与 WAV 一致，并行与线程切换通过。20 份计时 WAV 全部与 R0 逐字节一致，六种形状均通过行分配检查，P1-C 每轮命中打包路径。主机关闭 VAE Lane 对拍回退，Android 仅交叉编译。

见[复验命令](../inference/README.md#p1-c-dit-九列-f16-复验)。日志、配置、构建摘要、计时表和音频在本机 `assets/out/profiles-daCl7uaS/`，板端目录为 `~/code/voxcpm1.5-qcom/profiles-daCl7uaS/`。

## P1-D DiT 九列 Q8 融合（2026-12-23）

QCS8550 CPU 后端，3 线程，CPU5～7 performance（2.8032 / 2.8032 / 3.1872 GHz），启动前最高 CPU 热区温度 32.9～40.8 °C。CFG-QAT P-full + GPTQ149-A12，固定克隆音色、seed 42、10 步、CFG 2.0、tempo 0.85、串行 VAE。九列 all、行分配 auto，DiT 仅重排 21 个 Q8_0，转精度计数全零。R0 作数值对照，AB、P1-C、P1-D 同构建各五轮交错。P1-D 仅在 P1-C 上增加 `VOXCPM_DIT_Q8_FUSE9=on`，默认关闭。

按 RTF 取中位轮，耗时单位 ms。短句 27 个 patch，变速后 5.072880 s；长句 84 个 patch，变速后 15.805760 s。

| 组 | 句 | 轮 | Prefill | Decode | 合计 | DiT 每 patch | 首块变速音频 | RTF |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| AB | 短 | 2 | 777 | 4949 | 5726 | 107.1 | 1391 | 1.128747 |
| P1-C | 短 | 3 | 777 | 4562 | 5339 | 103.4 | 1344 | 1.052459 |
| P1-D | 短 | 5 | 778 | 4231 | 5009 | 91.2 | 1304 | 0.987408 |
| AB | 长 | 5 | 1225 | 15725 | 16950 | 109.2 | 1837 | 1.072394 |
| P1-C | 长 | 2 | 1225 | 14537 | 15762 | 105.8 | 1794 | 0.997231 |
| P1-D | 长 | 5 | 1228 | 13504 | 14732 | 93.2 | 1760 | 0.932065 |

P1-D 短句、长句 RTF 比 AB 分别低 12.52%、13.09%，比 P1-C 低 6.18%、6.53%。短句五轮为 0.986028～0.990364，长句为 0.930800～0.933014。短句中位轮仅余 63.88 ms。RTF 排除加载、建图和预热，结果仅覆盖这两句和当前温度范围，未验证持续运行。

独立短句画像按 27 个 patch 摊销。P1-C 到 P1-D 的 Q8 矩阵乘从 48.95 降至 37.79 ms/patch。每次 DiT 前向仍有 21 次 Q8 投影，打包从 21 次降至 7 次共享打包和 7 次 SwiGLU 融合打包。含第 0 层保留的 F16 路径 SwiGLU，打包与 SwiGLU 合计从 5.93 降至 3.99 ms/patch。

板端九列 72 组基线、48 组 F16 打包和 12 组融合 MLP 与 ggml 逐位一致。四组 L2 导出一致，L4 cond0 完全相同、首帧 mu cos 0.999335、136 帧正常停止。142 帧同源 QAT 学生开环平均 cos 0.999906401，最低 0.997723222（帧 13），CSV、F32 逐字节一致。L4 与克隆长短句的逐帧 latent 和 WAV 一致，并行与线程切换通过。30 份计时 WAV 与对应 R0 逐字节一致，六种形状全部通过加权行分配检查。主机关闭 VAE Lane 验证回退，Android 仅交叉编译。

见[复验命令](../inference/README.md#p1-d-dit-九列-q8-融合复验)。本机 `assets/out/profiles-W2qCWMRw/` 和板端 `~/code/voxcpm1.5-qcom/profiles-W2qCWMRw/results/` 保存日志、配置、构建摘要、计时表和音频。

## 复测条件

- 两端均用 CPU5～7、3 线程、克隆音色、seed 42、10 步、tempo 0.85，串行测速关闭画像和 trace。RTF =（Prefill + Decode）÷ 变速后音频时长，排除加载、建图和预热。
- [QCS8550](../inference/README.md#p1-a-转置卷积复验) 使用 performance 和 `OMP_NUM_THREADS=3 taskset -c 5-7`。本次温度 33.3～45.5 °C。DiT 九列 all、行分配 auto，`cpu_q4 + mlp` 仅重排 21 个 Q8_0，LM 影子关闭，Prefill 使用 repack_only、音频后缀和四列 FMLAL。P1-A 在 AB 上仅增加 `VOXCPM_VAE_Q8_LANE=on`，默认关闭。日志与音频见 `assets/out/p1a/`。
- [SM6650](../inference/README.md#sm6650-部署与合成) 使用 NDK r27d 构建和 `OMP_NUM_THREADS=3 taskset e0`，测速时锁定 performance 并记录温度，结束后恢复 walt。本次热区 30.6～45.7 °C，电池 24～25 °C，三轮 RTF 差异均在 0.4% 以内。九列 `f16` 与 A4 均显式设置。日志与音频见 `inference/autoresearch/logs/sm6650-c2-*`，L2、L4 与内核测试日志见 `assets/out/*sm6650-c2fd4ce*`。

## P0 性能基线

2026-12-22 选定 [P-full + A12](#p-full--a12-的-p1-a-验收2026-12-22) 的 QCS8550 九列双内核 + P0 联合优化 **AB** 作为后续内核优化的比较基线。关闭 P0 的 **R0** 用于数值对照。换构建后按[板端复验步骤](../inference/README.md#p0-复验)重跑 R0、AB 和候选组，在同一构建下交错测速。P0 开关默认关闭。短句与长句五轮 RTF 中位数为 1.129733 / 1.075367。下方 P-smoke 数字仅供历史对照。

### 旧模型复现配置与计时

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

以下摘要仅供核对归档实验。旧版板端的 `assets/smoke.npz` 对应主机的 `assets/out/p0/smoke.npz`。日志、画像和音频保存在本地 `assets/out/p0/results/`。未融合实验另存于 `assets/out/p0/unfused/`。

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

## 双板流式推理验收

2026-12-23 完成 M1。QCS8550 与 SM6650 各有 16 对 P1-D 和 R0 的 WAV 逐字节一致，分别有 2 对和 4 对达到生成上限。

**冻结项。** GGUF 为 `voxcpm1.5-0.5b-cfg-qat-P-full-fsq_mat19_gptq149_a12.gguf`，SHA-256 为 `ba2be68cf4c3db760de8796b68d6764decf6b097517a55d680bdedd470ddbab9`。固定分词器、CFG 单分支、CFG 值 2.0、10 步、44.1 kHz、每个 patch 4 个 latent 帧。保留 44 个 F16 矩阵，DiT 只允许重排第 1～7 层已有的 21 个 Q8_0 SwiGLU 矩阵。冻结停止规则、随机数消费顺序、量化舍入和归约语义。

源版本为 `b5a5d7f900a276e4adb768873f7452468e02955e` 加工作区 P1-D 和本轮变更；SM6650 使用独立部署包 `sm6650-m1/`（脚本、NDK r27d 构建产物、模型、mock 与配对清单，由 `SHA256SUMS` 固定）。所有路径相对仓库根目录，原始证据位于本机 `assets/out/`，不提交音频和大日志。

### 入口与回退

从 `inference/` 运行，构建方法见 [推理说明](../inference/README.md)。两套交叉构建都启用 `-DVOXCPM_BUILD_TESTS=ON`。当模型或硬件条件不符合预设时停止验收，保留失败目录。显式回退使用同一模型 R0，保留九列和 DiT MLP 重排，关闭 Prefill、VAE、五列及九列打包和融合实验。原版 `a12` 不能作 M1 回退。

| 板型 | 候选 | 基线 | 回退 | 九列与行分配 |
|---|---|---|---|---|
| QCS8550 | P1D | AB | R0 | all / auto，申请绑核，检查 6 个形状的边界和 CPU5～7 映射 |
| SM6650 | P1D 已验收 | AB 已验收 | R0 已验收 | 三组显式 all / off，Android 三线程池仍请求绑核，检查按配置均分 |

```bash
bash run_tests.sh --all
bash scripts/verify.sh --profiles AB,P1D
```

QCS8550 手动回退用 `bash scripts/run.sh --profile R0`。Android 验收入口在 `/data/local/tmp/voxcpm-mp/m1-android-XXXXXXXX/` 新建部署，逐组保存 `config.txt`，复用相同程序和库切回 R0 合成短句。困难集使用新目录中的独立批次，固定 seed 42、原速，保存原始 WAV 和日志。评分后 `report.tsv` 按 ID 对接错误率、相似度、DNSMOS 和 PCM 长度。全零仅识别数字静音，ASR 删除和插入只提示人工核查，不能据此认定漏读或重复。

[配对清单](../inference/tests/stream-pairs.tsv) 每行依次是子集、ID、seed、特征 SHA-256、参考转写和目标文本。每个子集 4 句，覆盖长短句、数字和标点。仅同板比较。串行及并行性能分列，未使用本轮验收墙钟计算性能基线。

### 主机实测

| 项目 | 结果 | 证据目录或文件 |
|---|---|---|
| 主机 L2、L4 | 两次 L2 均通过，cond0 最大差为 0，首帧 μ 余弦 0.999386，128 个 patch 正常停止，WAV 逐字节相同 | `m1-1ihgJvo0/{before,after}.{l2,l4,wav}` |
| 30 次同进程请求、4 次故障 | 30 次均为 49,392 个原速样本，F32 哈希 3273288204939280841，回收后线程 3，FD 计数 4（包含枚举目录） | `m1-1ihgJvo0/repeat.log` |
| 慢消费者 | 每次写入延迟 3 秒，队列峰值 1，快照 4,608 字节，提交等待 2,224 ms。预热和尾块借池，串并行变速 F32 一致，末次 flush 865 个样本 | `m1-1ihgJvo0/pressure/` |
| 评分链路冒烟 | zh/uttid_7 的 CER 5.263%、SIM 53.20、DNSMOS 2.99521。en/uttid_52 的 WER 0%、SIM 49.99、DNSMOS 3.49334。只用于检验评分链路 | `m1-1ihgJvo0/smoke/` |

#### 工作集

N 为每批 patch 数，P 为每个 patch 的 latent 帧数。增量路径在两块提示预热完成后使用 N + ceil(6/P) 个槽。P=4、N=3 时保留 5 个 patch，共 5,120 字节，组成 6 + 12 帧输入。每个并行任务持有独立的 4,608 字节输入，队列最多 2 个，另有生产者和消费者各 1 个。VAE 输出缓冲最多 21,168 个 float。尾块只交付有效样本。队列仍按任务申请快照。整句 WAV、逐帧 trace、录制对拍和逐节点画像单列。

主机探针在固定输入、固定 KV 容量、N=3、120 个 patch、tempo 0.85 下，复用同一批 Release 库，替换前后两份引擎源文件。逐帧记录普通 C++ `operator new` 次数、glibc `mallinfo2` 的 uordblks + hblkhd 和各缓冲容量。计数不含所有分配接口，堆值包括分配器缓存。仅供比较内存变化。原始曲线在 `memory-sNioGco9/{before,after,stream}.csv`。

| 模式 | 最终历史 patch | 原速 / 变速 WAV 容量（float） | 第一到最后取样间新增 new 调用 |
|---|---:|---:|---:|
| 改动前 WAV | 122 | 1,354,752 / 1,045,952 | 1,024 |
| 改动后 WAV | 5 | 1,354,752 / 1,045,952 | 71 |
| 纯 PCM | 5 | 0 / 0 | 8 |

前后 WAV 逐字节一致。纯 PCM 在索引 44～119 期间堆值保持 1,117,638,992 字节，Sonic 输出缓冲保持 26,421 个 float，未新增普通 new 调用。arena 全程 86,630,912 字节。Sonic 按每次产出并排空，容量随单块峰值变化。该测量只覆盖上述配置。

### QCS8550

`profiles-a7mbm7VV/` 为本次独立部署。CPU、OMP 3 线程、taskset 5～7，模型摘要见目录内 `checksums`。R0、AB、P1D 的 L2 导出、L4 WAV 和逐帧哈希、P-full QAT 学生同源开环 CSV/F32、短长句、并行及借池均通过。三组 L4 均为 cond0 一致、首帧 μ 余弦 0.999335、136 个 patch 正常停止。DiT 只复制 21 个 Q8_0，转换计数全零。六种形状均完成加权，见各组 `l4.split`。原生九列 72 + 48 + 12 组、五列 48 组、VAE 21 处状态通过。详见 `acceptance.txt`、`evidence.sha256` 和各组日志。

#### 16 条配对结果

独立目录 `profiles-a7mbm7VV/m1-7r3sxxD2/`。核查 `paired/{R0,P1D}/pairs.tsv`、逐帧 latent 哈希、停止标志、队列序号、原速采样长度和 WAV，16 对均相同。14 对自然停止，2 对超限，状态为 `MATCHED_WITH_TRUNCATION`。超限结果保留在分母内。

| 样本 | 两组生成上限 | 音频时长 | R0 识别错误率 |
|---|---:|---:|---:|
| hard_zh/uttid_60 | 1,270 patch | 203.20 s | CER 100% |
| hard_en/uttid_24 | 604 patch | 96.64 s | WER 43.02% |

在主机使用相同 seed、音色和文本，以修改前和修改后的两份探针程序复跑。两句分别复现超限，每句的前后 WAV 均逐字节相同。证据在 `m1-1ihgJvo0/{before,after}-hard{60,24}.{log,wav}`。这两例为原有停止问题，本轮未改变停止规则，也未排除样本重算。

主机在 eval 的 uv 环境对 QCS8550 R0 的原速 WAV 执行 `bash eval_all.sh --decode-root <上述目录>/score --langs 'zh en hard_zh hard_en'`。各子集仅 4 条，不能外推到 SM6650 的 124 条困难集。

| 子集 | CER/WER (%) | SIM ×100 | DNSMOS |
|---|---:|---:|---:|
| zh | 1.613 | 72.62 | 3.69966 |
| en | 5.299 | 58.60 | 3.38627 |
| hard_zh | 27.462 | 47.08 | 3.24774 |
| hard_en | 10.756 | 52.66 | 3.34721 |

#### 生命周期与显式回退

实测目录为 `profiles-a7mbm7VV/m1-7r3sxxD2/device/`。本轮慢消费者在压力测试后单独补跑。工作区在执行期间已有提交 `4a862f1`，构建所用已跟踪文件的差异与 `m1-1ihgJvo0/worktree.diff` 一致。编译参数、程序及库摘要见该目录的 `*.cmake` 和 `*.sha256`。

| 项目 | 核查结果 | 证据 |
|---|---|---|
| 回退 | P1D 后显式加载 R0，短句 WAV 与同构建 R0 完全一致 | `rollback.log`、`rollback.wav` |
| 重复请求 | 30 次正常请求各交付 49,392 个原速样本，哈希均与独立串行参考一致。首块取消、尾块取消、写回异常、结束异常各一次，随后恢复正常 | `stress/ref.log`、`stress/repeat.log` |
| 并行背压 | 预热与尾块借池命中。消费者每块延迟 3 秒，峰值 1 个快照、4,608 字节，提交等待 2,770.273 ms。四次写回合计 57,924 个变速样本，含 257 个 flush 样本，哈希与串行一致。另测慢回调取消 | `pressure/` |
| 一小时长短句交替 | 280 次正常停止，长短句各 140 次，各自 F32 哈希固定。回收后线程数 3，FD 计数 5。历史 5 个 patch，WAV 容量 0，Sonic 容量按文本分别为 26,408 和 26,040 个 float | `stress/hour.log` |
| 频率与温度 | 123 次采样，CPU5/6 均为 2,803,200 kHz，CPU7 为 3,187,200 kHz。部分温区读数返回 Invalid argument，仅保留有效数值作分析 | `thermal.log`、`m1-1ihgJvo0/work` |

进程峰值 RSS 1,279,548 KiB。请求回收后 RSS 第 59～122 次为 66,404 KiB，第 123 次升到 76,216 KiB，此后至第 280 次未继续增长。增长原因尚未定位，不能仅凭缓冲容量稳定签收整个进程的内存项。每次请求在同一进程中重建引擎，未覆盖跨请求常驻模型实例。

### SM6650 流式回归

实测目录为部署包 `sm6650-m1/assets/out/m1-android-cAdoC4eP/`（需挂载独立部署包才能通过主仓软链访问）。设备 volcano（SM6650，Android 16），NDK r27d 产物与 `runtime/libomp.so` 推送后 `sha256sum -c checksums` 全部通过。CPU5～7 `taskset e0`、OMP 3 线程，governor 实测后恢复 walt。Android 验收配置 固定 `VOXCPM_DIT_ROW_SPLIT=off`，三组 `config.txt` 分别显式记录九列 `all` 与各自特性开关。

#### 内核与三组数值

| 项目 | 结果 | 证据 |
|---|---|---|
| 原生内核逐位 | 九列 72 baseline + 48 pack9、五列 48 组、P0 matmul、repack、VAE lane off/on（`vae_q8_sdot lane=1`）全部逐位一致 | `dit-matmul9.log`、`feat-matmul5.log`、`prefill-matmul.log`、`repack-only.log`、`vae-repack.log`、`vae-{off,on}.log` |
| L2 | 三组 `voxcpm-prefill-forward` 退出码 0，dump 与 R0 逐字节一致 | `R0、AB、P1D/l2.log`、`dump/` |
| L4 | cond0 一致、frame0 μ 余弦 0.999489（≥0.999）、153 patch 正常停止（板间观测值，不与 QCS8550 的 136 比对）；`[dit-split] mode=off pin_requested=1 shapes=6` 且六形状均分 | `R0、AB、P1D/l4.log` |
| 开环 | `q8_copy=21 q8_to_q4=0 f16_to_q4=0 f16_to_q8=0`，F32 尺寸 142×1024 字节、CSV 帧序连续无 NaN | `R0、AB、P1D/open.log`、`open.csv`、`open.f32` |
| 同板逐字节 | AB、P1D 与 R0 的 `dump`、`l4.hash`、`l4.wav`、`open.csv`、`open.f32` 全部 `cmp` 一致；`short.wav`（58 路径、stop=1）一致 | 各组目录及脚本内 `cmp` |
| 显式回退 | P1D 后显式加载 R0，重放短句与同构建 R0 逐字节一致 | `rollback.log`、`rollback.wav` |

#### 16 条配对与生命周期

`pairs/{R0,P1D}/`：16 对的停止标志、逐帧 latent 哈希、原速采样长度与 WAV 均逐字节一致，状态 `MATCHED_WITH_TRUNCATION`。SM6650 超限 4 条：`hard_zh/uttid_60`（1,270 patch，203.20 s）与 `hard_en/uttid_24`（604 patch）与 QCS8550 相同；`en/uttid_320`（100 patch）与 `hard_zh/uttid_8`（310 patch）为板间数值差异落在停止阈值边缘的存量行为，仅记录不改动停止规则，同板两组仍逐字节一致。

| 项目 | 核查结果 | 证据 |
|---|---|---|
| 慢消费者与背压 | 队列容量 1、峰值 1、4,608 字节，提交等待 2,605.741 ms，四块快照（3/3/1/尾 flush）与串行 F32 一致；预热借池 `[warmup-team] begin threads=3` 与尾块借池 `[tail-team] decode threads=3` 命中；慢回调取消路径通过 | `pressure/` |
| 30 次重复与故障注入 | 30 次各交付 49,392 个原速样本，哈希与独立串行参考一致；首块取消、尾块取消、写回异常、结束异常各一次后恢复正常 | `stress/repeat.log` |
| 一小时长短句交替 | 197 次请求自然结束，长短句各自 F32 哈希固定，线程回收 3，每请求 fd=4，RSS 稳定约 55～58 MB；`[buffers] history=5 wav=0`，队列容量 1 峰值 1，arena 有界 | `stress/hour.log` |
| 温度与频率 | `m1-android` 期间最高约 60.9 °C，困难集期间最高约 66.1 °C（performance 锁频下采样 30 s 间隔），测后恢复 walt | `thermal.log`、`hard-036D3QNa/thermal.log` |

#### 124 条困难集

产物在 `hard-036D3QNa/`。固定 seed 42、原速、10 步、cfg 2.0、P1D 配置（`config.txt` 与设备 runner 逐项一致），124 条全部生成，无失败、无静音。

| 子集 | 条数 | CER/WER (%) | SIM ×100 | DNSMOS |
|---|---:|---:|---:|---:|
| hard_zh | 60 | 34.383 | 50.60 | 3.0863 |
| hard_en | 64 | 37.040 | 47.48 | 3.0179 |

逐条可追溯性见 `report.tsv`（seed、SHA-256、三项评分、核查标记、目标与识别文本）。核查标记：完整 50，超限 49（hard_zh 18、hard_en 31），漏读待审 56、插入/重复待审 23（多数与超限截断同源）。超限集中在绕口令、重复词与超长句等对抗文本，为存量模型的停止规则问题，单列不阻塞 M1；待人工听审样本以 `report.tsv` 核查列为准。此前 SM6650 无 P-full + A12 困难集实测，本轮即基线。

独立复跑 hard_zh 两次（首次因编排问题中断后重跑），60 条 WAV 逐字节一致，保留在 `hard-PCBPhX9L/first-attempt-hard_zh/` 与 `hard-3eOPC8il/first-attempt-hard_zh/` 作为确定性证据。

### 后续跟踪

- QCS8550 两条原有超限样本、RSS 阶跃单列追踪。保留当前默认部署。主机 31 项测试及全量 lint 通过，主机缺少 QEMU 的 SDOT 附加测试由 QCS8550 原生运行补充。
- SM6650 困难集 49 条超限与 74 条待听审样本属存量模型问题，单列跟踪；默认部署（Android 九列 `off`）与本轮验收显式开关（`all`）的差异已在 `config.txt` 记录。
