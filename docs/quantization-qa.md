# VoxCPM 量化验收与回归测试

**判断离线量化精度，先看 L0 文件检查和 L1 的真实录制输入。判断设备配置能否部署，再看目标设备的 L2 和 L4。** 每组影子权重配置通过 L4 后，才能采纳该配置的音频和 RTF。

§4 的实测除标明 VoxCPM1.5 的部分外，均来自 VoxCPM-0.5B。§6 的门槛和 §8 的历史决策沿用该版本的校准依据。VoxCPM1.5 已重录夹具，沿用原门槛，旧记录保留作依据。

[主机回归](#1-主机回归) · [通过条件](#2-通过条件) · [设备复验](#3-设备复验与测速) · [实测结果](#4-在役蒸馏版实测) · [失败排查](#5-失败排查) · [数值门槛](#6-数值门槛与校准依据) · [候选方案](#7-验证候选方案) · [历史决策](#8-历史决策)

## 1. 主机回归

在 Linux x86_64 仓库根目录用 Bash 执行。默认验收 `models/voxcpm1.5-0.5b-distill-unified-q4_0.gguf`（CFG 蒸馏版，当前部署目标），FP16 基准必须与它同源。模型准备见[量化 README](../quantization/README.md#构建)，构建量化器时显式设置 `-DGGML_OPENMP=OFF`。当前候选 L1 有两项超差。用 `SKIP_L2=1 ./quantization/run_qa.sh --report-only` 查看完整诊断，另行运行主机 L2 和 L4。下面的脚本启用 `set -e`，若 QA 失败，须单独执行末行的 L4 命令。

```bash
set -eo pipefail
cd model-export
source .venv/bin/activate
cd ..

for file in models/voxcpm1.5-0.5b-distill-unified-{fp16,q4_0}.gguf \
            models/voxcpm-tokenizer.gguf assets/mock/{manifest.json,prefill.npz,lm_init.npz,lm_steps.npz,reference.wav}; do
    test -s "$file" || { echo "文件缺失或为空 $file" >&2; exit 1; }
done
python - <<'PY'
import json
from pathlib import Path

root = Path("assets/mock")
count = json.loads((root / "manifest.json").read_text())["num_frames"]
for i in range(count):
    path = root / "captures" / f"frame_{i:04d}.npz"
    if not path.is_file() or not path.stat().st_size:
        raise SystemExit(f"录制帧缺失或为空 {path}")
PY

cmake -S inference -B inference/build-host -DCMAKE_BUILD_TYPE=Release
cmake --build inference/build-host --target voxcpm-prefill-forward tts-bin -j"$(nproc)"
out=$(mktemp -d)
echo "本轮日志和音频保存在 $out"
./quantization/run_qa.sh 2>&1 | tee "$out/qa.log"
MODEL=voxcpm1.5-0.5b-distill-unified-q4_0.gguf DIT_QC=off OUT="$out/l4.wav" bash inference/scripts/guard_l4.sh 2>&1 | tee "$out/l4.log"
```

[`run_qa.sh`](../quantization/run_qa.sh) 依次执行 FP16 自对照、L0、L1 主验收与压力测试、单步辅助诊断和 L2。最后一条命令单独运行[主机 L4](../inference/scripts/guard_l4.sh)。x86 主机无 I8MM，影子权重不会派生。

## 2. 通过条件

**先检查日志中是否有跳过项。** 如果缺少 `prefill.npz`，Python 脚本会直接报错。如果找不到主机二进制，回归脚本会跳过 L2。只看到“QA 链全部通过”无法确认覆盖完整。

| 检查 | 日志中应看到的结果 | 判定范围 |
| --- | --- | --- |
| FP16 自对照 | 第一次主验收的 15 项最大绝对误差均为 0 | 验证同一权重在两侧计算一致。脚本只断言常规门槛，需核对零误差 |
| L0 文件 | `[L0] 全部门槛通过`，VoxCPM-0.5B 在役版 201 个 F16 张量逐字节一致，VoxCPM1.5 以实际类型分布为准 | 全文件类型、布局和反量化误差，见 §6.3 |
| L1 模型 | 第二次主验收的 15 项全部为 OK，词嵌入专项和结构断言通过 | 仅用 `prefill.npz` 判断模型量化精度，见 §6.1 |
| L2 C++ | `[Summary] PASS` 且退出码 0 | 9 个中间量、FSQ、双 KV 和 3 项首步衔接，见 §6.6 |
| L4 闭环 | 主机出现 `GUARD PASS`。设备逐组核对 cond0、首帧 mu 和 stop | 确认实际配置能完成生成，见 §3 和 §6.4 |
| 蒸馏 DiT 专项 | 默认配置须保持 GGUF 混合精度。变更 DiT 时须完成同源开环回放，优化内核时还须验证计算等价性 | 见 [§6.7](#67-蒸馏-dit-专项验收)。需单独执行和核对，L4 Guard 不覆盖这些检查 |
| L3 设备 A/B | 两组均通过 L4，日志确认影子派生符合预期 | 同条件比较每帧耗时、RTF 和内存代价 |

L1 将量化权重反量化后，与 FP16 基准分别注入同一份 PyTorch 模型。两侧使用相同输入和计算精度。L2 对比 C++ 和原仓录制值，误差还包括实现差异。两者都只覆盖 prefill 及首步衔接。修改 DiT 或 AudioVAE 后还要检查闭环的 latent、停止行为和音频。

## 3. 设备复验与测速

### 3.1 部署与对拍

1. 按[推理部署说明](../inference/README.md)同步同一构建的程序、动态库及其链接目标、模型、分词器、克隆音色特征与转写，以及完整的 `assets/mock/`。交叉编译目标为 `armv8.6-a+dotprod+i8mm`。
2. 在目标设备执行 [L2](../inference/README.md#l2-与-l4-对拍)。保持默认数值对拍，勿加 `--no-golden` 或 `--no-seam`。L2 默认关闭 prefill 影子。
3. 按[在役配置](shadow-weights.md#在役配置与日志)设置影子权重，再用 `tts-bin --backend cpu --threads 3 --timesteps 10` 跑 L4。传入 `prefill.npz`、`manifest.json`、`--x0-dir` 指向的原始 `captures/` 和 `reference.wav`。换板、重建或切换配置后均须复验。
4. 按 §6.4 检查 L4 日志。未通过的配置不能用于合成或报告 RTF。

| 设备 | 启动方式 | 设备特有检查 |
| --- | --- | --- |
| [QCS8550](../inference/README.md#qcs8550-l4-对拍) | `OMP_NUM_THREADS=3 taskset -c 5-7` | 确认加载本次构建的 `libggml-cpu.so.0` 及其链接目标 |
| [SM6650](../inference/README.md#sm6650-部署与合成) | `OMP_NUM_THREADS=3 taskset e0` | 记录温度，约 45 °C 以上可能降频 |

### 3.2 核对影子权重

按[影子权重专题](shadow-weights.md#在役配置与日志)逐项核对 `QC 影子派生` 日志，记录设备 L4、合成和测速使用的同一组配置。VoxCPM-0.5B 默认双 LM 单步的 `q8_to_q4` 分别为 72 和 18，VoxCPM1.5 推算为 72 和 24。VoxCPM-0.5B 蒸馏 DiT 须符合 [§6.7](#67-蒸馏-dit-专项验收) 的混合精度要求。

### 3.3 比较两组性能

测试 LM 单步影子时，一组使用[在役配置](shadow-weights.md#在役配置与日志)，另一组只改 `VOXCPM_LM_QC=off`。两组分别跑 L4，再按[三核基准命令](architecture.md#72-arm64-三核-cpu-基准)用同一克隆音色、文本、seed 和绑核交替测速。对拍使用原速，测速固定 `--timesteps 10 --enable-time-stretch --tempo 0.85`。

**RTF = (prefill 毫秒 + decode 毫秒) / (变速后秒数 × 1000)**。使用串行日志和 [rtf.awk](../inference/scripts/rtf.awk)，排除加载、建图和预热。取回 WAV 与日志，按 §4 的表格报告中位数所在轮次。若生成帧数不同，同时比较每帧解码耗时。

## 4. 在役蒸馏版实测

本节全部为 VoxCPM-0.5B 蒸馏版的记录。本节开头和 §4.1～4.2 记录修复前的实验。精度保护基线见 [§4.3](#43-蒸馏-dit-精度保护)，默认加速后的结果见 [§4.4](#44-dit-五列矩阵乘法)。

**2026-12-17**，在 Linux x86_64 主机重建量化器，从同源 FP16 重量化，与在役文件逐字节一致（MD5 `aa854a4b94bbb59e9fcf9ce8beb80eda`）。使用原始 `assets/mock/`，seed 20260920，prefill 长度 130，录制 183 帧。

| 检查 | 结果 |
| --- | --- |
| FP16 自对照、L0 | 主验收轨误差全零。472 个张量全部通过，分档见 §6.3 |
| L1 主验收 | 15 项全过。lm_hidden 相对误差 0.00930，Pearson 0.99926。base_kv / res_kv 相对误差 0.00644 / 0.0123，首步 FSQ 翻转 0/1024 |
| 主机 L2 | FP16、Q4_0 均通过。Q4_0 双 KV 最大绝对误差 0.1875 / 0.21875，首步 residual_hidden 0.1531 |
| 主机 L4 | Guard 通过。首帧 mu / latent cos 为 0.999314 / 0.999465，182 帧正常停止 |
| QCS8550 L2、L4 | L2 通过。两组 L4 的 cond0 均通过，首帧 mu / latent cos 均为 0.999314 / 0.995852。在役 LM 生成 188 帧，索引 183 起现采。关闭 LM 影子生成 171 帧，两组均正常停止 |

QCS8550 使用 CPU5～7（performance）、3 线程，固定 prefill 为 `cpu_q8`。本次使用精度保护前的 `cpu_q4 + mlp`，DiT 的 12 个 MLP 矩阵实际转为 Q4_0。相同参数在当前版本仅重排 9 个 Q8_0 矩阵，不能复现这组旧配置。两组使用同一克隆音色和文本“你好，欢迎体验端侧语音合成。”，seed 42、10 步、tempo 0.85。交替各测三轮，表中取各组 RTF 居中的一轮，组内 WAV 逐字节一致。

| LM 单步影子 | Prefill | Decode | 合计 | 输出时长 | 解码帧数 | Decode 每帧 | RTF |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| cpu_q4（mlp） | 356 ms | 1871 ms | 2227 ms | 3.287750 s | 35 | 53.46 ms | 0.677 |
| off | 363 ms | 2258 ms | 2621 ms | 3.567687 s | 38 | 59.42 ms | 0.735 |

两组停止位置不同，整段耗时差包含帧数变化。每帧耗时覆盖 AR 和 VAE，不能据此单独推算 LM 内核加速比。

### 4.1 蒸馏 DiT 开环对拍

VoxCPM1.5 默认[开环参考](../assets/mock/dit_distill.npz)使用 `k12_single_v1/final` 学生检查点，摘要见文件内的 `checkpoint_sha256`。先按[导出说明](../model-export/README.md#蒸馏-dit-开环参考)用 `--check --gguf` 核验参考值和模型来源。每帧都重新输入录制的 mu、cond 和 x0，比较 10 步求解后的 latent。这样可以排除 LM 偏差和前一帧生成结果的影响。L4 的首帧使用运行时 mu 和官方 latent 参考，两组数值不可直接比较。

从仓库根目录执行。主机和 QCS8550 构建目录按[推理说明](../inference/README.md#构建)配置。板端先完成[模型与依赖部署](../inference/README.md#qcs8550-部署与合成)。

```bash
cmake --build inference/build-host --target voxcpm-dit-replay -j8
VOXCPM_DIT_QC=off VOXCPM_PREFILL_QC=off VOXCPM_LM_QC=off inference/build-host/examples/voxcpm-dit-replay \
  models/voxcpm1.5-0.5b-distill-unified-fp16.gguf assets/mock/dit_distill.npz > /tmp/dit-host.csv

b=inference/build-qcs8550
cmake --build "$b" --target voxcpm-dit-replay -j8
rsync -aR "$b"/examples/voxcpm-dit-replay "$b"/ggml/src/libggml*.so* assets/mock/dit_distill.npz qu:code/voxcpm1.5-qcom/
ssh qu 'cd ~/code/voxcpm1.5-qcom/inference && LD_LIBRARY_PATH=$PWD/build-qcs8550/ggml/src \
  VOXCPM_DIT_QC=cpu_q4 VOXCPM_DIT_QC_SCOPE=mlp VOXCPM_PREFILL_QC=cpu_q8 \
  VOXCPM_LM_QC=cpu_q4 VOXCPM_LM_QC_SCOPE=mlp \
  OMP_NUM_THREADS=3 taskset -c 5-7 ./build-qcs8550/examples/voxcpm-dit-replay \
  ../models/voxcpm1.5-0.5b-distill-unified-q4_0.gguf ../assets/mock/dit_distill.npz' > /tmp/dit-qcs.csv
```

工具将逐帧的索引、余弦相似度和最大绝对误差写到标准输出，诊断及汇总写到标准错误。退出码 0 表示完成计算。未设定量化通过门槛。

以下为 VoxCPM-0.5B 在 2026-12-18 的历史实测。原参考使用 v2 的 140k-best 检查点，SHA256 为 `8c4ad1ca221b355eaa6d1badbe44aa8879ade24e0681fc694aa036d9f5dd53cc`。183 帧来自同一句录制，索引从 0 开始。除第一行外，均使用同一份混合精度 GGUF。Q8 对照设置 `VOXCPM_DIT_QC=cpu_q8 VOXCPM_DIT_QC_SCOPE=all`，关闭影子用 `VOXCPM_DIT_QC=off`。

| 平台与 DiT 配置 | 首帧 cos | 平均 cos | 最低 cos | 最低值索引 |
| --- | ---: | ---: | ---: | ---: |
| x86 FP16，关闭影子 | 1.000000 | 1.000000 | 0.9999996 | 16 |
| x86 混合精度，关闭影子 | 0.999986 | 0.999962 | 0.999050 | 154 |
| QCS8550 关闭影子 | 0.999984 | 0.999959 | 0.998945 | 154 |
| QCS8550 Q8 全部 | 0.999962 | 0.999737 | 0.993628 | 113 |
| QCS8550 Q4 MLP，其余 Q8 | 0.997102 | 0.980060 | 0.536282 | 49 |

修复前的 Q4 MLP 两次运行的逐帧 CSV 逐字节一致。索引 49 在 Q8 和关闭影子时分别为 0.999687 和 0.999981。首帧无法代表整组输入。该样本用于定位数值偏差，不能单独校准通用门槛或推断音质，仍需多语句评测和 L4 验证。

VoxCPM1.5 蒸馏 DiT（P 布局，第 1～7 层 21 个 Q8_0）在 2026-12-20 用 [dit-qat 冒烟候选](../dit-qat/README.md#06-导出与推理链路p-smoke2026-12-20)复测：x86 与 QCS8550 的 `voxcpm-dit-replay` 都在索引 13 出现 cos 0.707～0.710（其余帧 mean 0.997），同源 F16 GGUF 两设备均 ≥ 0.9998，PyTorch 用相同 Q8_0 字节的 FP32 前向为 0.9997。该帧偏差需要 Q8_0 权重与 ggml F16 执行路径同时存在，归 inference 侧定位，与权重字节无关。QCS8550 的 DiT 影子重排对通用路径逐帧 cos 差 max 9.8e-4（索引 67），索引 13 不受影响。

2026-12-21 逐步归因（`VOXCPM_DIT_STEP_DUMP`，[dit-qat 分析 §7.4](../dit-qat/docs/training-P-lr1e-6-degradation.md)）：索引 13 的首个明显偏离在第 6 个 Euler 步（t=0.707 评估），主机 cos 0.9992、max\|Δ\| 0.16，QCS8550 0.9986、0.22，此后放大到 0.71；F16 权重路径全程 1.000000。来源是 ggml 对量化权重矩阵乘输入的动态 Q8_0 激活量化（每 32 元素一块），在 PyTorch 中对 21 个 Q8_0 矩阵模拟同口径量化即可逐步复现 ggml 的轨迹；单独启用任一矩阵都复现不了，属叠加效应。仅权重伪量化的 QAT 无法修正该误差，QAT 前向需加入激活伪量化。

### 4.2 第 0 层 MLP 的 Q4 重量化（2026-12-18）

在 QCS8550 上用 §4.1 的 183 组固定输入对比 15 种配置。实验程序单独分配各 MLP 投影的影子精度，16 个注意力矩阵和 7 个顶层矩阵始终使用 Q8。直接设置 `VOXCPM_DIT_QC_LAYERS=1,2,3` 也会过滤第 0 层注意力，无法隔离 MLP。全 Q4 MLP 和全 Q8 两组的逐帧结果分别与原始开环工具输出逐字节一致。

| 第 0 层 gate / up / down | 第 1～3 层 MLP | 索引 49 cos | 平均 cos | 最低 cos（索引） |
| --- | --- | ---: | ---: | ---: |
| Q4 / Q4 / Q4 | Q4 | 0.536282 | 0.980060 | 0.536282（49） |
| F16 / Q4 / Q4 | Q4 | 0.550911 | 0.980426 | 0.550911（49） |
| Q4 / F16 / Q4 | Q4 | 0.546948 | 0.984006 | 0.546948（49） |
| Q4 / Q4 / F16 | Q4 | 0.993676 | 0.985844 | 0.726981（55） |
| Q4 / Q4 / Q8 | Q4 | 0.995418 | 0.985679 | 0.728520（55） |
| F16 / F16 / F16 | Q4 | 0.994325 | 0.989123 | 0.674739（149） |
| Q4 / Q4 / Q4 | Q8 | 0.998739 | 0.987362 | 0.648233（36） |
| Q8 / Q8 / Q4 | Q8 | 0.998796 | 0.989109 | 0.492822（36） |
| F16 / F16 / F16 | Q8 | 0.999860 | 0.999793 | 0.992912（35） |
| Q8 / Q8 / Q8 | Q8 | 0.999687 | 0.999737 | 0.993628（113） |

第 0 层三个 F16 矩阵经 `requantize_f16_to_q4_0` 转换后，与 `quantize_row_q4_0_ref` 的 7,077,888 字节逐位一致。另用 PyTorch CUDA FP32 只替换全部 MLP 的量化后反量化权重，索引 49 的状态相对全精度轨迹的 cos 从第 5 步 0.993255 降至第 10 步 0.544380。无需 ARM 内核即可复现大幅偏差。

索引 49 对第 0 层 `down_proj` 与后续三层同时使用 Q4 尤其敏感。仅保护第 0 层仍有其他低相似度帧。全 Q8 与保留 GGUF 精度两组闭环对照见下节。

### 4.3 蒸馏 DiT 精度保护

2026-12-18 修复。[派生策略](../inference/src/dit-qc.h)对蒸馏模型的旧 `cpu_q4` 请求禁止降精度。默认 `mlp` 仅重排 GGUF 中第 1～3 层已有的 9 个 Q8_0 SwiGLU 权重。第 0 层、注意力、顶层投影均保持文件精度。LM 单步与 prefill 配置不变。显式 `cpu_q8 + all` 仅用于单独验证全 Q8。官方非蒸馏模型不变。

沿用 §4.1 的输入和回放命令，在 QCS8550（CPU5～7，3 线程）对拍。检查 `[LocDiT]` 日志应有 `q8_copy=9 q8_to_q4=0 f16_to_q4=0 f16_to_q8=0`。另设 `VOXCPM_DIT_QC=cpu_q8 VOXCPM_DIT_QC_SCOPE=mlp VOXCPM_DIT_QC_LAYERS=1,2,3` 跑相同输入。修复后逐帧 CSV 和 L4 WAV 分别与修复前显式选择这 9 个矩阵的对照逐字节一致。主机 `dit-qc` 测试检查槽位和精度选择。

| 方案 | 183 帧平均 cos | 最低 cos | 索引 49 cos | L4 首帧 latent cos（官方参考） | L4 停止索引 | DiT 平均每帧 |
|---|---:|---:|---:|---:|---:|---:|
| 旧 Q4 MLP | 0.980060 | 0.536282 | 0.536282 | 0.995852 | 187 | 24.9 ms |
| 全 Q8 对照 | 0.999737 | 0.993628 | 0.999687 | 0.999445 | 181 | 28.1 ms |
| 保留文件精度 | 0.999959 | 0.999063 | 0.999984 | 0.999470 | 177 | 115.7 ms |

修复后 L2 通过，L4 的 cond0 最大绝对误差为 0，首帧 mu cos 为 0.999314，178 帧正常停止。以上是同一句输入的诊断统计，未改变任何数值门槛。保留 F16 的代价是计算变慢。按[克隆合成示例](../inference/README.md#qcs8550-合成)在 performance 模式下测三轮，WAV 逐字节一致，RTF 分别为 1.618157、1.614751、1.619008。中位轮 prefill 374 ms、decode 7228 ms、合计 7602 ms、变速后时长 4.697938 s。尚未在多语句评测集上验证音质。

### 4.4 DiT 五列矩阵乘法

2026-12-18，QCS8550，Ubuntu arm64，CPU5～7，performance，3 线程。沿用 §4.3 的精度保护配置和同一份混合精度 GGUF。双 LM 使用 Q4 MLP，prefill 使用 Q8，DiT 保留 F16 并重排 9 个已有 Q8 张量。使用 10 步、seed 42、克隆音色、0.85 倍速，AR 和 VAE 串行。三句交替合成，各跑 3 轮。

[五列内核](../inference/src/dit-matmul.cpp)在 ARM 支持 FP16FML 时启用。一次读入 16 个权重，对 5 个位置分别做半精度输入、单精度累加的乘加，保留原三核构建的归约顺序。矩阵列数、布局或指令集不满足要求时走 ggml。此优化不改变模型、求解步数或量化类型。

- 板端 `dit-matmul-test` 显示 `FMLAL=1`，32 组与 ggml 逐位一致。覆盖 1024、4096 两种内积长度，小于线程数的行数、非整分行数与常规行数，以及零、小幅、常规和大幅输入。
- L2 通过。L4 的 cond0 最大绝对误差为 0，首帧 mu / latent cos 为 0.999314 / 0.999470，178 帧正常停止，DiT 平均耗时从 115.7 降至 39.4 ms/帧。L4 WAV 与 §4.3 保护版逐字节一致。
- 183 帧开环 CSV 与 §4.3 保护版逐字节一致，平均 cos 为 0.999959，最低 0.999063，索引 49 为 0.999984。CSV 记录余弦和最大绝对误差。

| 文本 | Prefill | Decode | 合计 | 变速后时长 | RTF 中位数 | 首块就绪 |
|---|---:|---:|---:|---:|---:|---:|
| 你好，欢迎体验端侧语音合成。 | 369 ms | 2795 ms | 3164 ms | 3.755063 s | 0.843 | 618 ms |
| 你好，欢迎体验 VoxCPM 语音合成模型。 | 380 ms | 3500 ms | 3880 ms | 4.697938 s | 0.826 | 630 ms |
| 今天下午，我们一起去图书馆读书。等到太阳快落山的时候，再沿着河边的小路慢慢走回家。 | 492 ms | 7788 ms | 8280 ms | 10.251500 s | 0.808 | 737 ms |

每行取该句 RTF 居中的一次，三轮同句 WAV 逐字节一致。首块就绪从 prefill 开始计时，包含区间内建图和预热。RTF 只计 prefill 和 decode，不含加载、建图和预热。短句冷启动仍有额外开销，以上结果不保证任意长度或温度下的实时性。

另用 `VOXCPM_PIPELINE_TRACE` 单独采集同一二进制默认开启加速和设置 `VOXCPM_DIT_FMLAL=off` 的结果。L4（178 帧）和克隆长句（109 帧）在开关前后的逐帧 latent 哈希分别一致，WAV 也逐字节一致。

假设 16 kHz 音频从首块就绪即连续播放，后续每块的余量（毫秒）为首块就绪时间加上此前累计样本数除以 16，再减去当前块就绪时间。长句共 38 块，关闭加速时后续 37 块均迟到，开启后无迟到块，最小余量为 46.6 ms。该推算仅验证 PCM 供应，未覆盖实际音频设备调度。

## 5. 失败排查

| 现象 | 先检查什么 | 如何定位 |
| --- | --- | --- |
| FP16 自对照误差非零 | 两侧是否加载同一文件，输入和计算精度是否相同 | 先排除模型装配和运行环境差异，再判断候选权重 |
| L0 类型或字节不符 | 同源模型、张量名、`dit.cfg_mlp.*` 是否完整 | 按 §6.3 对照直方图，检查卷积核折叠后的元素顺序 |
| L1 真实输入超差 | 第一个失败项的参考幅值、相对误差和 Pearson | 用 §7 打印全部结果，结合单步诊断区分嵌入、LM、KV 或首步衔接误差 |
| 只有随机压力输入误差很大 | 长度、双 KV、掩码、条件输入和首步位置等结构断言 | 结构断言必须通过。数值偏差按 §8.1 解读 |
| L1 通过，L2 失败 | 录制包是否完整，是否使用同一构建和预期影子配置 | 用同源 FP16 再跑一次 L2，按 §6.6 比较实现差异 |
| L4 未出现 cond0 日志或提前回退现采 | 首帧 cond、参考特征切片、录制帧路径和编号 | 补齐原始录制包后复验。超过录制长度才允许现采 |
| L4 报 `patch_size` 不符（旧版可能报 `cosine: size mismatch`） | 板端 `assets/mock/captures/` 是否残留上一版模型的帧文件 | `rsync -aR` 不带 `--delete` 可能在板上留下索引 ≥ `num_frames` 的旧捕获文件，引擎读到 `[1,64,2]` 后尺寸不符。对 `assets/mock/` 单独 `rsync -a --delete`。SM6650 先 `adb shell rm -rf /data/local/tmp/voxcpm-mp/mock` 再推送整包 |
| 首帧 mu 通过，但后续偏差较大 | 影子派生、首帧 latent、停止位置及音频 | 分别检查 DiT、LM 单步和 VAE。闭环误差逐帧累积，整段波形相关性只供参考 |

在主机仓库根目录执行 FP16 的 L2 对照。保持与待排查的 Q4_0 运行相同的线程、输入和环境变量。

```bash
(cd inference && ./build-host/examples/voxcpm-prefill-forward \
  --model ../models/voxcpm1.5-0.5b-distill-unified-fp16.gguf)
```

## 6. 数值门槛与校准依据

### 6.1 L1 真实输入主验收

[`validate_prefill_q4_0.py`](../quantization/validate_prefill_q4_0.py) 使用 `assets/mock/prefill.npz`。VoxCPM-0.5B 录制包含 86 个文本位置和 44 个音频位置，总长 130；VoxCPM1.5 重录后 T=141，15 项沿用原门槛。8 个中间量、2 组 KV、5 项首步衔接分别判定，任一项超差即失败。

设 `D = max|候选 − 参考|`，`A = max|参考|`。相对误差为 `D / max(A, 1e-30)`。每项都须满足相对误差上限和 `D ≤ 0.10 × A`。除 KV 外，还需满足展平后的 Pearson 下限。首步 FSQ 翻转数单独打印。

| 检查项 | 相对误差上限 | Pearson 下限 | 校准时的绝对上限 ÷ 参考幅值 |
| --- | ---: | ---: | ---: |
| feat_embed、combined_embed | 4.9e-3 | 0.9999 | 0.010 ÷ 2.042 |
| enc_outputs_raw、enc_outputs、residual_inputs | 1.54e-2 | 0.9998 | 3.0 ÷ 194.7 |
| lm_hidden | 1.91e-2 | 0.999 | 0.030 ÷ 1.570 |
| residual_outputs | 6.4e-3 | 0.9998 | 0.30 ÷ 46.98 |
| residual_hidden | 3.7e-3 | 0.9998 | 0.080 ÷ 21.39 |
| base_kv | 1.05e-2 | — | 0.15 ÷ 14.2 |
| res_kv | 1.6e-2 | — | 0.20 ÷ 12.5 |
| seam_raw | 1.37e-2 | 0.998 | 0.050 ÷ 3.651 |
| seam_fsq | 2.05e-2 | 0.998 | 0.040 ÷ 1.947 |
| seam_stop | 2.54e-2 | 0.998 | 0.15 ÷ 5.899 |
| seam_res | 1.17e-2 | 0.998 | 0.060 ÷ 5.109 |
| seam_mu | 1.02e-2 | 0.998 | 0.050 ÷ 4.921 |

**2026-09-20 校准依据**。录制数据变化后，编码器参考幅值从约 2477 变为 195，固定绝对门槛 3.0 的占用率从 0.08% 变为 68%。因此按固定录制的参考幅值换算相对门槛。表中最后一列仅用于追溯换算，运行时使用当次参考张量的幅值。

当时 `lm_hidden` 的 1024 个通道中只有 ch742 超过旧上限 0.020，最大误差 0.02149，Pearson 为 0.99939。不同录制与导出环境的最大误差为 0.014～0.022，L0 与已验收结果一致。先将绝对上限校准为 0.030，再换算为 0.0191。

**2026-12-20 VoxCPM1.5 复验**。FP16 主验收自对照全零，候选 L1 通过 13/15 项。`lm_hidden` 相对误差 2.82e-2 超限，`seam_fsq` 相对误差 3.71e-2 与 Pearson 0.99790 均超限。按 §6.5 撤回按候选实测值反推的两项放宽。各模块误差与主机 L2 结果见[量化验收快照](../quantization/README.md#验收快照)。

### 6.2 L1 单步辅助诊断

[Base LM](../quantization/validate_base_lm_q4_0.py)、[Residual LM](../quantization/validate_residual_lm_q4_0.py) 和 [Feat Encoder](../quantization/validate_feat_encoder_q4_0.py)检查模型结构并打印误差统计，数值参考线不触发脚本失败。双 LM 使用 `T_past ∈ {0,10,50,100}`，每组连续两步。Feat Encoder 的真实步数取自 `lm_steps.npz`。

| 阶段 | 诊断指标 | 2026-12-17 主机实测（VoxCPM-0.5B 蒸馏） | 2026-12-20 主机实测（VoxCPM1.5 蒸馏） |
| --- | --- | --- | --- |
| Base LM | fsq_hidden 最大绝对误差，参考线为网格步长的 1/3 | 3.4565e-2，低于 1/27 | 5.3342e-2，**高于 1/27**（FSQ 格点翻转，raw r=0.99994） |
| Residual LM | mu 最大绝对误差、最低 Pearson | 2.1572e-2 / 0.99998 | 2.0937e-2 / 0.99998 |
| Feat Encoder | mock ×10 的 curr_embed 最大绝对误差 ≤ 5e-2、最低 Pearson ≥ 0.999，真实开环最低 cos ≥ 0.999 | 4.6876e-3 / 0.99995，183 步最低 cos 0.99977 | 7.2399e-3 / 0.99996，128 步最低 cos 0.99993 |

随机输入按固定种子与原仓 FP32 对照。真实开环逐步使用录制输入，偏差包含录制环境和实现差异。

### 6.3 L0 文件检查与词嵌入专项

VoxCPM-0.5B 蒸馏版共 472 个张量，官方版少 4 个 `dit.cfg_mlp.*` F16 张量。两版 prefill 子树均为 245 个 Q8_0 和 81 个 F16。VoxCPM1.5 蒸馏版为 583 个张量：16 个 Q4_0（AudioVAE 普通卷积）、313 个 Q8_0、254 个 F16；prefill 子树 380 个 = 287 个 Q8_0 + 93 个 F16（residual 8 层、feat 8 层）。2026-12-20 L0 实测：Q4_0 最差 6.305e-2（界 1.267e-1）、Q8_0 最差 4.076e-3（界 4.470e-3）、254 个保留组逐字节一致；embed_tokens max|Δ| 1.776e-3、主幅值行 cos min 0.999913。L1 另检查词嵌入、FSQ 输入投影和首层注意力 V 投影的类型。实验档 K 量化仅允许出现在双 LM 的 MLP 投影或单独识别的 Q4_K 词嵌入方案中。

[`validate_block_level.py`](../quantization/validate_block_level.py) 按张量计算 `max|Δ| / max(amax, 1e-30)`，其中 amax 取 FP16 参考张量的最大绝对值。Q4_0 和 Q8_0 的门槛包含 FP16 scale 舍入项和 1% 余量。

| 类型 | 代码门槛 | 2026-12-17 主机实测（VoxCPM-0.5B 蒸馏版） |
| --- | --- | --- |
| Q4_0 | (1/8 + 2⁻¹¹) × 1.01 ≈ 0.1267 | 13 个，最差 0.06220 |
| Q8_0 | (1/254 + 2⁻¹¹) × 1.01 ≈ 0.004470 | 258 个，最差 0.004083 |
| Q4_K、Q5_K、Q6_K | 0.25，仅检查结构健全性 | 在役模型无此类型 |
| F16 保留组 | 逐字节一致 | 201 个全部一致 |

L1 脚本另对 `embed_tokens` 做块级检查。全表最大绝对误差须 ≤ 2e-2。只对参考幅值 ≥ 1e-3 的行检查最低余弦相似度，Q8_0 须 ≥ 0.9999，实验档 Q4_K 须 ≥ 0.994。本次 Q8_0 实测最大误差 9.613e-4，最低余弦相似度 0.999936。

### 6.4 L4 闭环判据

- 进程退出码为 0，日志出现 `[slice] prefix_cond ==`。首帧 cond 最大绝对误差超过 1e-6 时引擎退出。缺少参考 cond 时可能跳过该检查，须确认日志存在。
- `[m5] frame0` 的 mu cos ≥ 0.999，`[tts]` 显示 `stop=1`。记录 latent cos 和停止索引。首帧 mu 在 DiT 和 LM 单步之前产生，无法单独证明这两个模块正确。
- 录制帧覆盖索引 0 至 `manifest.json` 中的 `num_frames - 1`。检查首次回退现采的索引，闭环停止帧数允许与录制不同。
- 主机和 [Android Guard](../inference/scripts/guard_device_l4.sh) 还要求至少 100 帧。Android 脚本对同源官方参考保留首帧 latent cos ≥ 0.996 的检查。蒸馏 DiT 的目标与官方录制不同，沿用 `tts-bin` 的 base-ref 信息级标记，仅报告 latent，避免用跨模型差异校准量化门槛。显式指定正数 `LATENT_BAR` 可强制检查。§4 的 QCS8550 结果按该板对拍流程记录，未执行 Android Guard。

### 6.5 门槛变更规则

**禁止按候选结果反向调整门槛。** 先固定输入和实现，核对历史基准，再记录复现条件、误差分布、实现差异和预留余量。L2 校准还必须覆盖同输入的 FP16 实现差异。决策依据见[架构 D9、D10](architecture.md#8-设计决策记录)。

[录制工具](../model-export/tools/record_mock.py) 固定全局种子并通过生成接口显式传入 `seed=20260920`。旧版只设置全局种子，原仓会重新抽取生成种子。因此即使 `prefill.npz` 逐位一致，后续噪声和停止位置也可能不同。重录时保留同批整包并记录环境和帧数，复用历史结果前核对实际输入，详见[导出回归记录](../model-export/README.md#导出回归记录)。

### 6.6 L2 实现对拍

[`voxcpm-prefill-forward`](../inference/tools/prefill_forward.cpp) 读取 `prefill.npz`、`lm_init.npz` 和 `lm_steps.npz`。前缀超过 512 个位置时工具报错退出。下表使用最大绝对误差，前 9 项检查 Pearson，首步 3 项检查余弦相似度。

| 检查项 | 最大绝对误差上限 | Pearson 下限 | 余弦下限 |
| --- | ---: | ---: | ---: |
| feat_encoder_out | 0.075 | 0.9995 | — |
| feat_embed | 0.060 | 0.9985 | — |
| combined_embed | 0.030 | 0.9995 | — |
| enc_outputs_raw、enc_outputs、residual_inputs | 3.9 | 0.9999 | — |
| lm_hidden | 0.043 | 0.9980 | — |
| residual_outputs | 1.0 | 0.9997 | — |
| residual_hidden | 0.15 | 0.9994 | — |
| base_kv | 0.52 | — | — |
| res_kv | 0.30 | — | — |
| seam raw_hidden | 0.13 | — | 0.999 |
| seam res_in(recon) | 0.053 | — | 0.9985 |
| seam residual_hidden | 0.21 | — | 0.999 |

FSQ 单独检查。网格步长为 1/9，绝对误差大于半格 1/18 记一次翻转，翻转率必须小于 1%。

**2026-09-20 校准依据**。旧构建路径失效曾导致 L2 长期跳过。恢复后，在相同录制输入上分别运行 FP16 和 Q4_0。首步 residual_hidden 的旧上限甚至低于 FP16 实测误差。两项新上限按已验收基准实测值的 1.3 倍向上取整，并核对 FP16 余量。

**2026-12-20 VoxCPM1.5 设备复验**。QCS8550（aarch64）上默认 `q4_0` 的 L2 通过：`lm_hidden` 最大绝对误差 3.57e-2（上限 4.3e-2）、Pearson 0.998052（下限 0.9980），`residual_hidden` 1.219e-1 / 0.999576；同模型在 x86 主机为 4.69e-2 / 0.997490 与 1.484e-1 / 0.999288，两项超差。差异来自 F16 实现不同（D9），校准 1.5 门槛时须分别记录两种主机的实测。

| 项目 | FP16 | Q4_0 | 旧上限 | 新上限 |
| --- | ---: | ---: | ---: | ---: |
| base_kv | 0.172 | 0.393 | 0.31 | 0.52 |
| seam residual_hidden | 0.145 | 0.157 | 0.14 | 0.21 |

### 6.7 蒸馏 DiT 专项验收

QCS8550 和 SM6650 使用相同判据，分别留存结果。换板、重新构建或变更影子配置后，先按 §6.4 跑目标设备的 L4，并检查下列权重日志。改动 DiT 权重、派生策略或计算实现时，再按 §4.1 做同源开环回放。

**混合精度必须保持。** 对 VoxCPM-0.5B 在役蒸馏 GGUF，按 `dit.*` 的二维权重统计。4 层各有 4 个注意力矩阵和 3 个 SwiGLU 矩阵，另有 7 个通用顶层矩阵和 2 个蒸馏 `cfg_mlp` 矩阵，共 37 个。第 1～3 层 SwiGLU 的 9 个矩阵为 Q8_0，其余 28 个为 F16。另有 18 个一维 F16 张量，合计 55 个张量。VoxCPM1.5 蒸馏 DiT 为 8 层、91 个张量（65 个二维、26 个一维），离线量化按同一规则把第 1～7 层 SwiGLU 的 21 个矩阵定为 Q8_0、其余 F16（`--dry-run` 证实，`record_distill_dit --gguf` 已核对 91 个张量与检查点同源）；2026-12-20 的 128 帧录制在主机开环回放时出现明显偏差（索引 13）。2026-12-20 合成链路迁移后的 L4：主机 FP16 frame0 mu cos 0.999750 通过，默认 `q4_0` 0.998857 未达 0.999（QCS8550 为 0.998910），与 L1 `lm_hidden` 超差同源；D4 在 1.5 上的离线量化范围仍待多语句 L4 与开环回放定论。VoxCPM1.5 官方 DiT 不走这条保护路径，默认影子 `off`。

在默认配置的 `[LocDiT]` 日志中核对 `q8_copy`：VoxCPM-0.5B 为 9，VoxCPM1.5 为 21（QCS8550 已实测，且 `q4_copy`、`q8_to_q4`、`f16_to_q4`、`f16_to_q8` 均为 0）；DiT 全 F16 的候选（如 `dit_fsq_lm10`）三开关全关，无 DiT 派生记录。用 [dit-qc-test](../inference/tests/dit_qc_test.cpp) 验证选中的层和投影（8 层 → 21 槽，scope `all` 排除 F16 源后 20 槽，全 F16 → 0 槽）。出现额外降精度即判失败，缺少派生记录时不能确认默认配置已生效。

**同源开环必须覆盖全部录制帧。** 核验检查点与 GGUF 来源后，从同批 `manifest.json` 读取 `N = num_frames`。VoxCPM1.5 的 `dit_distill.npz` 中 `latent_ref` 形状应为 `[N,64,4]`，CSV 索引须从 0 连续覆盖到 N−1，无重复。更换录制后，用同一批输入重跑基线和候选。逐帧记录 latent cos 和最大绝对误差，报告平均 cos、最低 cos 及对应索引，并与同设备已验收基线逐帧比较。遇到异常下降，列出帧号和两组数值并排查。缺帧或非有限数值不能通过。工具退出码 0 仅表示完成计算。

VoxCPM-0.5B 的 183 帧与 §4.4 的最低值 0.999063 仅为该模型的历史实测记录。§6.4 中 Android Guard 的 0.996 只用于官方模型与官方参考的首帧比较。蒸馏开环的绝对门槛待覆盖多语句、多音色和两块板的误差分布后，按 §6.5 独立校准。

**VoxCPM1.5 九列内核等价性。** 保持同设备、二进制、输入、种子和线程配置，单独切换 [VOXCPM_DIT_MATMUL9](../inference/README.md#dit-九列矩阵乘法)。`off` 基线仍须使用同样的 DiT 影子。关闭影子会改变 Q8_0 点积路径，无法作为内核等价性的基线。

1. 先跑 [dit-matmul9-test](../inference/tests/dit_matmul9_test.cpp)，查 `FMLAL=1 I8MM=1`、72 组逐位通过。包含四种 F16 和两种 Q8_0 矩阵，1～3 线程、零输入、随机输入、尾列离群值和舍入边界。主机只验回退。
2. 对 P 布局，分别用 `off`、`f16`、`q8`、`all` 跑 §6.4 和同源开环。核对重排、实际命中与行分配。要求四组 L4 都通过，且完整开环 CSV 和第三个参数导出的 F32 文件均与 `off` 逐字节一致。
3. L4 与固定克隆合成分别按下方哈希命令比较每帧 latent 与 WAV。通过后关闭画像与 trace，交错测五轮，报告每组 DiT 耗时及 RTF 中位数。换设备或重建后复验。
4. 全 F16 DiT 候选另跑 `off` 和 `f16`，三个影子开关显式关闭。旧五列测试独立保留。

P-smoke 的开环参考与默认蒸馏检查点不同。从 `model-export/` 运行下列命令以当前 mock 生成独立参考，再将参考与整包 mock 同步到板端。旧的 128 帧参考不能与 142 帧输入混用。

```bash
source .venv/bin/activate
mkdir -p ../assets/out/dit9
python -m tools.record_distill_dit --dit-weights ../dit-qat/runs/smoke/P/final/model.safetensors \
  --weights-dir ../assets/qat/P-smoke --out ../assets/out/dit9/smoke.npz --layout P \
  --gguf ../models/voxcpm1.5-0.5b-distill-qat-P-smoke-fsq_lm10-f16-q4_0.gguf
```

在 QCS8550 的 `inference/` 目录，按[推理说明](../inference/README.md#qcs8550-l4-对拍)先用同一模型和四种配置逐组完成 L4，再执行开环检查。

```bash
set -euo pipefail
export LD_LIBRARY_PATH="$PWD/build-qcs8550/ggml/src" OMP_NUM_THREADS=3
export VOXCPM_LM_QC=off VOXCPM_PREFILL_QC=off VOXCPM_DIT_QC=cpu_q4 VOXCPM_DIT_QC_SCOPE=mlp
unset VOXCPM_DIT_FMLAL VOXCPM_DIT_QC_LAYERS
model=../models/voxcpm1.5-0.5b-distill-qat-P-smoke-fsq_lm10-f16-q4_0.gguf
out=../assets/out/dit9
for mode in off f16 q8 all; do
  VOXCPM_DIT_MATMUL9=$mode taskset -c 5-7 ./build-qcs8550/examples/voxcpm-dit-replay \
    "$model" "$out/smoke.npz" "$out/$mode.f32" >"$out/$mode.csv" 2>"$out/$mode.log"
  cmp "$out/off.csv" "$out/$mode.csv"
  cmp "$out/off.f32" "$out/$mode.f32"
done
```

**五列内核必须与原实现等价。** 对仅改变计算路径的优化，在同一设备上固定二进制、模型、输入、种子、线程、绑核和采样参数。使用默认路径和 `VOXCPM_DIT_FMLAL=off` 各跑一次，按以下条件验收。

1. [dit-matmul-test](../inference/tests/dit_matmul_test.cpp) 输出 `FMLAL=1`，32 组结果与 ggml 逐位一致。默认 L4 日志也须出现 `[LocDiT] FMLAL=1`。只走通用回退时，记录为未覆盖加速路径。
2. 两组同源开环 CSV 逐字节一致。两组 L4 均通过 §6.4，再对相同克隆输入做合成对照。
3. L4 和克隆合成各自比较开关前后的逐帧 latent 哈希及 WAV，必须完全一致。分别设置 `VOXCPM_PIPELINE_TRACE=on.csv` 和 `VOXCPM_PIPELINE_TRACE=off.csv`，并将对应音频保存为 `on.wav` 和 `off.wav`。每组在独立目录用 Bash 比较帧号、哈希和音频，排除耗时列。

```bash
test -s on.csv.frames.csv && test -s off.csv.frames.csv &&
  cut -d, -f1,2 on.csv.frames.csv > on.hashes &&
  cut -d, -f1,2 off.csv.frames.csv > off.hashes &&
  cmp on.hashes off.hashes && cmp on.wav off.wav
```

## 7. 验证候选方案

沿用 §1 的工作目录和虚拟环境。先用在役模型验证命令，再将 `candidate` 换成同源候选路径。若更换模型系列，同时更换 FP16 基准。

```bash
candidate=models/voxcpm1.5-0.5b-distill-unified-q4_0.gguf
baseline=models/voxcpm1.5-0.5b-distill-unified-fp16.gguf
python quantization/validate_prefill_q4_0.py \
  --gguf "$candidate" --fp16 "$baseline" --report-only
```

`--report-only` 会打印 15 项的 OK 或 FAIL，结构和词嵌入断言仍然生效。若对 `run_qa.sh` 使用该选项，它只会传给 L0 和 L1 主脚本，L2 仍执行硬断言。诊断运行退出码为 0 不能作为验收结论。

正式验收时去掉诊断选项，显式指定基准。脚本默认按文件名将 `-q4_0.gguf` 替换为 `-fp16.gguf`，自定义名称可能无法正确推导。

```bash
FP16_GGUF="$baseline" ./quantization/run_qa.sh "$candidate"
```

通过后在 §3 的对拍和测速命令中显式传 `--model` 指向已部署的候选文件。记录模型标识、录制批次、影子配置、误差、停止位置、性能和采纳或回退原因。

## 8. 历史决策

以下数据用于追溯当时的实验，适用范围取决于当时的模型、录制输入和执行路径。当前验收使用 §6 的门槛。

| 方案 | 当时的观测 | 决策 |
| --- | --- | --- |
| 双 LM 和 Feat Encoder 使用 Q8_0 | 单步检查通过。选择性调整注意力和 MLP 后，curr_embed 最低 Pearson 为 0.99756，低于 0.999。降低 Feat Encoder MLP 精度也未通过 | 保留 Q8_0 |
| LM MLP 使用 Q4_K、Q5_K 或 Q6_K | enc_raw 最大误差 8.009，Pearson 0.99868，首步多项超差 | 三档均未采用 |
| K 量化加入 imatrix 权重 | 仅完成生效性检查，未完成正式精度验收 | 未采用 |
| 词嵌入改为 Q4_K | 当时 14 项中 8 项超差，Q8_0 通过 | 保留 Q8_0 |
| AudioVAE 转置卷积改为 Q8_0 | 157 步解码 SNR 33.7 dB，Pearson 0.99979，新增噪声占既有噪声 2.4% | 采用 |
| DiT 只量化第 1～3 层 SwiGLU | 其他二维矩阵保留 F16，179 帧 FP32 回放对照通过 | 用于当前离线量化 |
| LM 单步仅对 MLP 派生 Q4_0 | 2026-09-20 记录首帧 mu cos 0.999485，强制回放 171 帧 stop 一致，LM 从 30.3 降至 27.0 ms/帧 | 采用 |
| LM 单步全层派生 Q4_0 | 旧实验记录 19.2 ms/帧，mu cos 0.9964，低于 0.999 | 未采用 |

### 8.1 随机输入只做压力测试

2026-09-18 的随机输入实验使用随机整数 token 和正态分布音频特征，对照原仓 FP32。Base LM 第 7、23 层出现异常大的激活，编码器幅值可达 2477。一个样例的 enc_raw 最大误差约 350，Pearson 约 0.76，base_kv 最大误差约 14。

逐组恢复注意力、MLP、词嵌入和 Feat Encoder 的 FP16 权重均未消除发散。恢复全部 Base LM 二维权重可消除该现象，但增加约 321 MiB。真实录制输入通过验收，因此保留 Q8_0。压力测试继续检查前缀长度、双 KV 长度、上下文、条件输入逐位一致和首步位置，数值仅供定位。

### 8.2 官方版 DiT AdaRound 实验

**2026-10-01，SM6650，CPU，`VOXCPM_DIT_QC=cpu_q8`**。旧模型 `voxcpm-0.5b-unified-dit-adaround-q8_0.gguf` 为 688 MiB，含 171 个 F16、13 个 Q4_0 和 284 个 Q8_0 张量。该组合只验证了 cpu_q8，当前蒸馏版未使用 AdaRound。

对 26 个 DiT 矩阵学习舍入，使用 194 帧重放校准。相对当时基准，要求 Pearson ≥ 0.995、平均绝对误差 ≤ 0.05、最大绝对误差 ≤ 参考幅值的 10%。

| 方法 | Pearson | 平均绝对误差 | 最大绝对误差 |
| --- | ---: | ---: | ---: |
| 全部 26 个矩阵使用 AdaRound | 0.99724 | 0.0405 | 0.448 |
| 注意力、投影和时间条件使用 AdaRound，第 0 层 MLP 保留 F16 | 0.99805 | 0.0343 | — |
| 普通舍入（RTN） | 0.792 | — | 4.00 |

CV3-Eval `zero_shot/zh` 两组均使用 6 步、CFG 2.0、seed 42。表中为历史汇总值。

| 指标 | q4_0 基线 | adaround-q8_0 |
| --- | ---: | ---: |
| ZH-CER (%) | 3.791 | 3.945 |
| SIM ×100 | 70.29 | 69.74 |
| DNSMOS | 3.741 | 3.732 |

历史记录中的逐条 CER 计数为更差 51、更好 37、持平 413，合计 501，与标注的 500 条不符。逐条比例待核对原始结果 `CV3-Eval/results/voxcpm_q8adaround_ts6/zero_shot/zh/`。

历史 RTF 使用当时的 prefill+decoder 口径，与 §4 的变速后口径分开解读。

| 口径 | q4_0 基线 | adaround-q8_0 | Δ |
| --- | ---: | ---: | ---: |
| 500 条均值（ts=6） | 1.937 | 1.943 | +0.3% |
| 单条（ts=6） | 1.871 | 1.870 | ≈0 |
| 单条（ts=10） | 2.427 | 2.445 | +0.7% |

两组运行时都使用 Q8_0 GEMM。旧基准加载时将 26 个 F16 矩阵转为 Q8_0，AdaRound 产物省去这一步，权重驻留减少约 37 MB。6 步和 10 步的 DiT 耗时分别约 57 和 102 ms/帧。当时 LM、滚动窗口 VAE、Feat Encoder 分别约 25.0、42.4、5.8 ms/帧。后续流式 VAE 实测见[架构 D11](architecture.md#8-设计决策记录)。

当前源码已移除 `tools.run_adaround_dit`、`validate_dit_adaround.py`、`--dit-full-q8` 和 `--dit-q8-list`。复现此实验需使用历史版本。
