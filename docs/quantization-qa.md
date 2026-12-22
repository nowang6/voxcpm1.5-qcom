# VoxCPM1.5 量化验收与回归测试

**判断离线量化精度，先看 L0 文件检查和 L1 的真实录制输入。判断设备配置能否部署，再看目标设备的 L2 和 L4。** 每组影子权重配置通过 L4 后，才能采纳该配置的音频和 RTF。

验收使用同批录制和 §6 的原定门槛。

[主机回归](#1-主机回归) · [通过条件](#2-通过条件) · [设备复验](#3-设备复验与测速) · [单分支 DiT 回放](#4-cfg-单分支-dit-回放与归因) · [失败排查](#5-失败排查) · [数值门槛](#6-数值门槛与校准依据) · [候选方案](#7-验证候选方案) · [设计决策](architecture.md#8-设计决策记录)

## 1. 主机回归

在 Linux x86_64 仓库根目录用 Bash 执行。默认验收 `models/voxcpm1.5-0.5b-cfg-k12_single_v1-q4_0.gguf`（默认策略回归，默认部署为 P-full + A12，仅重排 DiT MLP），FP16 基准必须与它同源。模型准备见[量化 README](../quantization/README.md#构建)，构建量化器时显式设置 `-DGGML_OPENMP=OFF`。默认产物 L1 有两项超差。用 `SKIP_L2=1 ./quantization/run_qa.sh --report-only` 查看完整诊断，另行运行主机 L2 和 L4。下面的脚本启用 `set -e`，若 QA 失败，须单独执行末行的 L4 命令。

```bash
set -eo pipefail
cd model-export
source .venv/bin/activate
cd ..

for file in models/voxcpm1.5-0.5b-cfg-k12_single_v1-{fp16,q4_0}.gguf \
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
MODEL=voxcpm1.5-0.5b-cfg-k12_single_v1-q4_0.gguf DIT_QC=off OUT="$out/l4.wav" bash inference/scripts/guard_l4.sh 2>&1 | tee "$out/l4.log"
```

[`run_qa.sh`](../quantization/run_qa.sh) 依次执行 FP16 自对照、L0、L1 主验收与压力测试、单步辅助诊断和 L2。最后一条命令单独运行[主机 L4](../inference/scripts/guard_l4.sh)。x86 主机无 I8MM，影子权重不会派生。

## 2. 通过条件

**先检查日志中是否有跳过项。** 如果缺少 `prefill.npz`，Python 脚本会直接报错。如果找不到主机二进制，回归脚本会跳过 L2。只看到“QA 链全部通过”无法确认覆盖完整。

| 检查 | 日志中应看到的结果 | 判定范围 |
| --- | --- | --- |
| FP16 自对照 | 第一次主验收的 15 项最大绝对误差均为 0 | 验证同一权重在两侧计算一致。脚本只断言常规门槛，需核对零误差 |
| L0 文件 | `[L0] 全部门槛通过`，保留的 F16 张量逐字节一致，按候选的实际类型分布检查 | 全文件类型、布局和反量化误差，见 §6.3 |
| L1 模型 | 第二次主验收的 15 项全部为 OK，词嵌入专项和结构断言通过 | 仅用 `prefill.npz` 判断模型量化精度，见 §6.1 |
| L2 C++ | `[Summary] PASS` 且退出码 0 | 9 个中间量、FSQ、双 KV 和 3 项首步衔接，见 §6.6 |
| L4 闭环 | 主机出现 `GUARD PASS`。设备逐组核对 cond0、首帧 mu 和 stop | 确认实际配置能完成生成，见 §3 和 §6.4 |
| CFG 单分支 DiT 专项 | 默认配置须保持 GGUF 混合精度。变更 DiT 时须完成同源开环回放，优化内核时还须验证计算等价性 | 见 [§6.7](#67-cfg-单分支-dit-专项验收)。需单独执行和核对，L4 Guard 不覆盖这些检查 |
| L3 设备 A/B | 两组均通过 L4，日志确认影子派生符合预期 | 同条件比较每帧耗时、RTF 和内存代价 |

L1 将量化权重反量化后，与 FP16 基准分别注入同一份 PyTorch 模型。两侧使用相同输入和计算精度。L2 对比 C++ 和原仓录制值，误差还包括实现差异。两者都只覆盖 prefill 及首步衔接。修改 DiT 或 AudioVAE 后还要检查闭环的 latent、停止行为和音频。

## 3. 设备复验与测速

### 3.1 部署与对拍

1. 按[推理部署说明](../inference/README.md)同步同一构建的程序、动态库及其链接目标、模型、分词器、克隆音色特征与转写，以及完整的 `assets/mock/`。交叉编译目标为 `armv8.6-a+dotprod+i8mm`。
2. 在目标设备执行 [L2](../inference/README.md#l2-与-l4-对拍)。保持默认数值对拍，勿加 `--no-golden` 或 `--no-seam`。L2 默认关闭 prefill 影子。
3. 按模型对应的[在役配置](shadow-weights.md#在役配置与日志)设置影子权重，再用 `tts-bin --backend cpu --threads 3 --timesteps 10` 跑 L4。传入 `prefill.npz`、`manifest.json`、`--x0-dir` 指向的原始 `captures/` 和 `reference.wav`。换板、重建或切换配置后均须复验。
4. 按 §6.4 检查 L4 日志。未通过的配置不能用于合成或报告 RTF。

| 设备 | 启动方式 | 设备特有检查 |
| --- | --- | --- |
| [QCS8550](../inference/README.md#qcs8550-l4-对拍) | `OMP_NUM_THREADS=3 taskset -c 5-7` | 确认加载本次构建的 `libggml-cpu.so.0` 及其链接目标 |
| [SM6650](../inference/README.md#sm6650-部署与合成) | `OMP_NUM_THREADS=3 taskset e0` | 记录温度，约 45 °C 以上可能降频 |

### 3.2 核对影子权重

按[影子权重专题](shadow-weights.md#在役配置与日志)逐项核对 `QC 影子派生` 日志，记录设备 L4、合成和测速使用的同一组配置。默认 CFG-PTQ量化版的 BaseLM、ResidualLM 单步 `q8_to_q4` 分别为 72 和 24，DiT 按 [§6.7](#67-cfg-单分支-dit-专项验收) 检查。保留 F16 分组的候选须按模型选择配置。

### 3.3 比较两组性能

测试 LM 单步影子时，一组使用[在役配置](shadow-weights.md#在役配置与日志)，另一组只改 `VOXCPM_LM_QC=off`。两组分别跑 L4，再按[三核基准命令](architecture.md#72-arm64-三核-cpu-基准)用同一克隆音色、文本、seed 和绑核交替测速。对拍使用原速，测速固定 `--timesteps 10 --enable-time-stretch --tempo 0.85`。

**RTF = (prefill 毫秒 + decode 毫秒) / (变速后秒数 × 1000)**。使用串行日志和 [rtf.awk](../inference/scripts/rtf.awk)，排除加载、建图和预热。取回 WAV 与日志，按 §4 的表格报告中位数所在轮次。若生成帧数不同，同时比较每帧解码耗时。

## 4. CFG 单分支 DiT 回放与归因

### 4.1 CFG 单分支 DiT 开环对拍

VoxCPM1.5 默认[开环参考](../assets/mock/references/cfg/k12_single_v1/dit.npz)使用 `k12_single_v1/final` 学生检查点，摘要见文件内的 `checkpoint_sha256`。先按[导出说明](../model-export/README.md#cfg-单分支-dit-开环参考)用 `--check --gguf` 核验参考值和模型来源。每帧都重新输入录制的 mu、cond 和 x0，比较 10 步求解后的 latent。这样可以排除 LM 偏差和前一帧生成结果的影响。L4 的首帧使用运行时 mu 和官方 latent 参考，两组数值不可直接比较。

从仓库根目录执行。主机和 QCS8550 构建目录按[推理说明](../inference/README.md#构建)配置。板端先完成[模型与依赖部署](../inference/README.md#qcs8550-部署与合成)。

```bash
cmake --build inference/build-host --target voxcpm-dit-replay -j8
VOXCPM_DIT_QC=off VOXCPM_PREFILL_QC=off VOXCPM_LM_QC=off inference/build-host/examples/voxcpm-dit-replay \
  models/voxcpm1.5-0.5b-cfg-qat-P-full-fsq_mat19_gptq149_a12.gguf assets/mock/references/cfg/k12_single_v1/dit.npz > /tmp/dit-host.csv

b=inference/build-qcs8550
cmake --build "$b" --target voxcpm-dit-replay -j8
rsync -aR "$b"/examples/voxcpm-dit-replay "$b"/ggml/src/libggml*.so* assets/mock/references/cfg/k12_single_v1/dit.npz qu:code/voxcpm1.5-qcom/
ssh qu 'cd ~/code/voxcpm1.5-qcom/inference && LD_LIBRARY_PATH=$PWD/build-qcs8550/ggml/src \
  VOXCPM_DIT_QC=cpu_q4 VOXCPM_DIT_QC_SCOPE=mlp VOXCPM_PREFILL_QC=off VOXCPM_LM_QC=off \
  OMP_NUM_THREADS=3 taskset -c 5-7 ./build-qcs8550/examples/voxcpm-dit-replay \
  ../models/voxcpm1.5-0.5b-cfg-qat-P-full-fsq_mat19_gptq149_a12.gguf ../assets/mock/references/cfg/k12_single_v1/dit.npz' > /tmp/dit-qcs.csv
```

工具将逐帧的索引、余弦相似度和最大绝对误差写到标准输出，诊断及汇总写到标准错误。退出码 0 表示完成计算。未设定量化通过门槛。

### 4.2 P-smoke 的逐步误差

VoxCPM1.5 CFG 单分支 DiT（P 布局，第 1～7 层 21 个 Q8_0）在 2026-12-20 用 [dit-qat-distill 冒烟候选](../dit-qat-distill/README.md#06-导出与推理链路p-smoke2026-12-20)复测：x86 与 QCS8550 的 `voxcpm-dit-replay` 都在索引 13 出现 cos 0.707～0.710（其余帧 mean 0.997），同源 F16 GGUF 两设备均 ≥ 0.9998，PyTorch 用相同 Q8_0 字节的 FP32 前向为 0.9997。QCS8550 的 DiT 影子重排对通用路径逐帧 cos 差 max 9.8e-4（索引 67），索引 13 不受影响。

2026-12-21 逐步归因（`VOXCPM_DIT_STEP_DUMP`，[dit-qat-distill 分析 §7.4](../dit-qat-distill/docs/training-P-lr1e-6-degradation.md)）：索引 13 的首个明显偏离在第 6 个 Euler 步（t=0.707 评估），主机 cos 0.9992、max\|Δ\| 0.16，QCS8550 0.9986、0.22，此后放大到 0.71；F16 权重路径全程 1.000000。来源是 ggml 对量化权重矩阵乘输入的动态 Q8_0 激活量化（每 32 元素一块），在 PyTorch 中对 21 个 Q8_0 矩阵模拟同口径量化即可逐步复现 ggml 的轨迹；单独启用任一矩阵都复现不了，属叠加效应。仅做权重伪量化无法复现这一激活误差。

### 4.3 CFG 单分支 DiT 精度保护

默认 P 布局只重排第 1～7 层已有的 21 个 Q8_0 矩阵。核对[派生日志](shadow-weights.md#在役配置与日志)，按 [§6.7](#67-cfg-单分支-dit-专项验收) 做全帧对照。详见[CFG 单分支 DiT 的精度保护](shadow-weights.md#cfg-单分支-dit-的精度保护)。

## 5. 失败排查

| 现象 | 先检查什么 | 如何定位 |
| --- | --- | --- |
| FP16 自对照误差非零 | 两侧是否加载同一文件，输入和计算精度是否相同 | 先排除模型装配和运行环境差异，再判断候选权重 |
| L0 类型或字节不符 | 同源模型、张量名、`dit.cfg_mlp.*` 是否完整 | 按 §6.3 对照直方图，检查卷积核折叠后的元素顺序 |
| L1 真实输入超差 | 第一个失败项的参考幅值、相对误差和 Pearson | 用 §7 打印全部结果，结合单步诊断区分嵌入、LM、KV 或首步衔接误差 |
| 只有随机压力输入误差很大 | 长度、双 KV、掩码、条件输入和首步位置等结构断言 | 结构断言必须通过。随机输入的数值偏差仅用于定位，量化验收以真实录制的 `prefill.npz` 为准 |
| L1 通过，L2 失败 | 录制包是否完整，是否使用同一构建和预期影子配置 | 用同源 FP16 再跑一次 L2，按 §6.6 比较实现差异 |
| L4 未出现 cond0 日志或提前回退现采 | 首帧 cond、参考特征切片、录制帧路径和编号 | 补齐原始录制包后复验。超过录制长度才允许现采 |
| L4 报 `patch_size` 不符 | 板端 `assets/mock/captures/` 是否残留上一版模型的帧文件 | `rsync -aR` 不带 `--delete` 可能在板上留下索引 ≥ `num_frames` 的旧捕获文件，导致跨批次读取。对 `assets/mock/` 单独 `rsync -a --delete`。SM6650 先 `adb shell rm -rf /data/local/tmp/voxcpm-mp/mock` 再推送整包 |
| 首帧 mu 通过，但后续偏差较大 | 影子派生、首帧 latent、停止位置及音频 | 分别检查 DiT、LM 单步和 VAE。闭环误差逐帧累积，整段波形相关性只供参考 |

在主机仓库根目录执行 FP16 的 L2 对照。保持与待排查的 Q4_0 运行相同的线程、输入和环境变量。

```bash
(cd inference && ./build-host/examples/voxcpm-prefill-forward \
  --model ../models/voxcpm1.5-0.5b-cfg-k12_single_v1-fp16.gguf)
```

## 6. 数值门槛与校准依据

### 6.1 L1 真实输入主验收

[`validate_prefill_q4_0.py`](../quantization/validate_prefill_q4_0.py) 使用 `assets/mock/prefill.npz`。2026-12-20 录制的 T=141，15 项沿用原门槛。8 个中间量、2 组 KV、5 项首步衔接分别判定，任一项超差即失败。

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

| 阶段 | 诊断指标 | 2026-12-20 主机实测（VoxCPM1.5 CFG-PTQ） |
| --- | --- | --- |
| Base LM | fsq_hidden 最大绝对误差，参考线为网格步长的 1/3 | 5.3342e-2，**高于 1/27**（FSQ 格点翻转，raw r=0.99994） |
| Residual LM | mu 最大绝对误差、最低 Pearson | 2.0937e-2 / 0.99998 |
| Feat Encoder | mock ×10 的 curr_embed 最大绝对误差 ≤ 5e-2、最低 Pearson ≥ 0.999，真实开环最低 cos ≥ 0.999 | 7.2399e-3 / 0.99996，128 步最低 cos 0.99993 |

随机输入按固定种子与原仓 FP32 对照。真实开环逐步使用录制输入，偏差包含录制环境和实现差异。

### 6.3 L0 文件检查与词嵌入专项

默认 CFG-PTQ GGUF 共 583 个张量，prefill 子树含 287 个 Q8_0 和 93 个 F16。L1 另检查词嵌入、FSQ 输入投影和首层注意力 V 投影的类型。实验档 K 量化仅允许出现在双 LM 的 MLP 投影或单独识别的 Q4_K 词嵌入方案中。

[`validate_block_level.py`](../quantization/validate_block_level.py) 按张量计算 `max|Δ| / max(amax, 1e-30)`，其中 amax 取 FP16 参考张量的最大绝对值。Q4_0 和 Q8_0 的门槛包含 FP16 scale 舍入项和 1% 余量。

| 类型 | 代码门槛 | 默认 CFG 单分支模型主机实测（2026-12-20） |
| --- | --- | --- |
| Q4_0 | (1/8 + 2⁻¹¹) × 1.01 ≈ 0.1267 | 16 个，最差 0.06305 |
| Q8_0 | (1/254 + 2⁻¹¹) × 1.01 ≈ 0.004470 | 313 个，最差 0.004076 |
| Q4_K、Q5_K、Q6_K | 0.25，仅检查结构健全性 | 在役模型无此类型 |
| F16 保留组 | 逐字节一致 | 254 个全部一致 |

L1 脚本另对 `embed_tokens` 做块级检查。全表最大绝对误差须 ≤ 2e-2。只对参考幅值 ≥ 1e-3 的行检查最低余弦相似度，Q8_0 须 ≥ 0.9999，实验档 Q4_K 须 ≥ 0.994。本次 Q8_0 实测最大误差 1.776e-3，最低余弦相似度 0.999913。

### 6.4 L4 闭环判据

- 进程退出码为 0，日志出现 `[slice] prefix_cond ==`。首帧 cond 最大绝对误差超过 1e-6 时引擎退出。缺少参考 cond 时可能跳过该检查，须确认日志存在。
- `[m5] frame0` 的 mu cos ≥ 0.999，`[tts]` 显示 `stop=1`。记录 latent cos 和停止索引。首帧 mu 在 DiT 和 LM 单步之前产生，无法单独证明这两个模块正确。
- 录制帧覆盖索引 0 至 `manifest.json` 中的 `num_frames - 1`。检查首次回退现采的索引，闭环停止帧数允许与录制不同。
- 主机和 [Android Guard](../inference/scripts/guard_device_l4.sh) 还要求至少 100 帧。Android 脚本对同源官方参考保留首帧 latent cos ≥ 0.996 的检查。CFG 单分支 DiT 的目标与官方录制不同，沿用 `tts-bin` 的 base-ref 信息级标记，仅报告 latent，避免用跨模型差异校准量化门槛。显式指定正数 `LATENT_BAR` 可强制检查。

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

### 6.7 CFG 单分支 DiT 专项验收

QCS8550 和 SM6650 使用相同判据，分别留存结果。换板、重新构建或变更影子配置后，先按 §6.4 跑目标设备的 L4，并检查下列权重日志。改动 DiT 权重、派生策略或计算实现时，再按 §4.1 做同源开环回放。

**混合精度必须保持。** CFG 单分支 DiT 有 8 层、91 个张量。默认 P 布局的 65 个二维矩阵中，第 1～7 层的 21 个 SwiGLU 矩阵为 Q8_0，其余 44 个矩阵和 26 个一维张量均为 F16。全 F16 DiT 候选关闭全部影子。官方版没有 单分支精度保护，须关闭 DiT 影子。

在启用 P 布局重排的 `[LocDiT]` 日志中核对 `q8_copy=21`（QCS8550 已实测，且 `q4_copy`、`q8_to_q4`、`f16_to_q4`、`f16_to_q8` 均为 0）；DiT 全 F16 的候选（如 GPTQ149-A12）三开关全关，无 DiT 派生记录。用 [dit-qc-test](../inference/tests/dit_qc_test.cpp) 验证选中的层和投影（8 层 → 21 槽，将其中一个源换为 F16 后剩 20 槽，全 F16 → 0 槽）。出现额外降精度即判失败，缺少派生记录时不能确认所请求的重排已生效。

**同源开环必须覆盖全部录制帧。** 核验检查点与 GGUF 来源后，从同批 `manifest.json` 读取 `N = num_frames`。VoxCPM1.5 的 `references/cfg/k12_single_v1/dit.npz` 中 `latent_ref` 形状应为 `[N,64,4]`，CSV 索引须从 0 连续覆盖到 N−1，无重复。更换录制后，用同一批输入重跑基线和候选。逐帧记录 latent cos 和最大绝对误差，报告平均 cos、最低 cos 及对应索引，并与同设备已验收基线逐帧比较。遇到异常下降，列出帧号和两组数值并排查。缺帧或非有限数值不能通过。工具退出码 0 仅表示完成计算。

§6.4 中 Android Guard 的 0.996 只用于官方模型与官方参考的首帧比较。单分支 DiT 开环的绝对门槛待覆盖多语句、多音色和两块板的误差分布后，按 §6.5 独立校准。

**VoxCPM1.5 九列内核等价性。** 保持同设备、二进制、输入、种子和线程配置，单独切换 [VOXCPM_DIT_MATMUL9](../inference/README.md#dit-九列矩阵乘法)。`off` 基线仍须使用同样的 DiT 影子。关闭影子会改变 Q8_0 点积路径，无法作为内核等价性的基线。

1. 先跑 [dit-matmul9-test](../inference/tests/dit_matmul9_test.cpp)，查 `FMLAL=1 I8MM=1`、72 组逐位通过。包含四种 F16 和两种 Q8_0 矩阵，1～3 线程、零输入、随机输入、尾列离群值和舍入边界。主机只验回退。
2. 对 P 布局，分别用 `off`、`f16`、`q8`、`all` 跑 §6.4 和同源开环。核对重排、实际命中与行分配。要求四组 L4 都通过，且完整开环 CSV 和第三个参数导出的 F32 文件均与 `off` 逐字节一致。
3. L4 与固定克隆合成分别按下方哈希命令比较每帧 latent 与 WAV。通过后关闭画像与 trace，交错测五轮，报告每组 DiT 耗时及 RTF 中位数。换设备或重建后复验。
4. 全 F16 DiT 候选另跑 `off` 和 `f16`，三个影子开关显式关闭。

P-full + A12 性能组使用 QAT 学生自身的 FP32 参考，常规 deploy 开环使用冻结 QAT 教师参考。从 `model-export/` 运行下列命令以当前 mock 生成独立参考，已有文件时加 `--check` 复算核对。将参考与整包 mock 同步到板端。旧的 128 帧参考不能与 142 帧输入混用。

```bash
source .venv/bin/activate
python -m tools.record_distill_dit --dit-weights ../dit-qat-distill/runs/P-full/final/model.safetensors \
  --weights-dir ../assets/weights/cfg-qat/P-full --out ../assets/mock/references/cfg-qat/P-full/dit.npz --layout P \
  --gguf ../models/voxcpm1.5-0.5b-cfg-qat-P-full-fsq_mat19_gptq149_a12.gguf
```

在 QCS8550 的 `inference/` 目录，按[推理说明](../inference/README.md#qcs8550-l4-对拍)先用同一模型和四种配置逐组完成 L4，再执行开环检查。

```bash
set -euo pipefail
export LD_LIBRARY_PATH="$PWD/build-qcs8550/ggml/src" OMP_NUM_THREADS=3
export VOXCPM_LM_QC=off VOXCPM_PREFILL_QC=off VOXCPM_DIT_QC=cpu_q4 VOXCPM_DIT_QC_SCOPE=mlp
unset VOXCPM_DIT_FMLAL VOXCPM_DIT_QC_LAYERS
model=../models/voxcpm1.5-0.5b-cfg-qat-P-full-fsq_mat19_gptq149_a12.gguf
out=../assets/out/dit9
mkdir -p "$out"
for mode in off f16 q8 all; do
  VOXCPM_DIT_MATMUL9=$mode taskset -c 5-7 ./build-qcs8550/examples/voxcpm-dit-replay \
    "$model" ../assets/mock/references/cfg-qat/P-full/dit.npz "$out/$mode.f32" >"$out/$mode.csv" 2>"$out/$mode.log"
  cmp "$out/off.csv" "$out/$mode.csv"
  cmp "$out/off.f32" "$out/$mode.f32"
done
```

L4 和克隆合成各自比较开关前后的逐帧 latent 哈希及 WAV，必须完全一致。分别设置 `VOXCPM_PIPELINE_TRACE=on.csv` 和 `VOXCPM_PIPELINE_TRACE=off.csv`，并将对应音频保存为 `on.wav` 和 `off.wav`。每组在独立目录用 Bash 比较帧号、哈希和音频，排除耗时列。

```bash
test -s on.csv.frames.csv && test -s off.csv.frames.csv &&
  cut -d, -f1,2 on.csv.frames.csv > on.hashes &&
  cut -d, -f1,2 off.csv.frames.csv > off.hashes &&
  cmp on.hashes off.hashes && cmp on.wav off.wav
```

## 7. 验证候选方案

沿用 §1 的工作目录和虚拟环境。先用在役模型验证命令，再将 `candidate` 换成同源候选路径。若更换模型系列，同时更换 FP16 基准。

```bash
candidate=models/voxcpm1.5-0.5b-cfg-k12_single_v1-q4_0.gguf
baseline=models/voxcpm1.5-0.5b-cfg-k12_single_v1-fp16.gguf
python quantization/validate_prefill_q4_0.py \
  --gguf "$candidate" --fp16 "$baseline" --report-only
```

`--report-only` 会打印 15 项的 OK 或 FAIL，结构和词嵌入断言仍然生效。若对 `run_qa.sh` 使用该选项，它只会传给 L0 和 L1 主脚本，L2 仍执行硬断言。诊断运行退出码为 0 不能作为验收结论。

正式验收时去掉诊断选项，显式指定基准。脚本默认按文件名将 `-q4_0.gguf` 替换为 `-fp16.gguf`，自定义名称可能无法正确推导。

```bash
FP16_GGUF="$baseline" ./quantization/run_qa.sh "$candidate"
```

通过后在 §3 的对拍和测速命令中显式传 `--model` 指向已部署的候选文件。记录模型标识、录制批次、影子配置、误差、停止位置、性能和采纳或回退原因。
