# 影子权重

影子权重是推理时为特定计算阶段准备的矩阵副本。同一个 BaseLM 的 MLP 矩阵，磁盘上是 Q8_0，prefill 用重排后的 Q8_0，逐帧解码用重新量化的 Q4_0。三者可以同时存在，GGUF 文件保持不变。

**判断实际精度要看模型、阶段和派生日志。** VoxCPM-0.5B 蒸馏模型的 LM 单步和 DiT 都传 `cpu_q4 + mlp`，只有 LM 单步会降到 Q4_0。
VoxCPM1.5 蒸馏版按同一保护规则保留 44 个 F16 矩阵，仅重排第 1～7 层已有的 21 个 Q8_0 矩阵。QCS8550 已于 2026-12-20 核对 `q8_copy=21` 且转精度计数全零。
**FP16 和保留 F16 分组的候选默认三开关全关。** 必须显式设置 `VOXCPM_PREFILL_QC=off VOXCPM_LM_QC=off`，避免重新量化。DiT 全 F16 时必须设置 `VOXCPM_DIT_QC=off`。仅上游保留 F16、蒸馏 DiT 仍为 P 布局的候选（如 QAT `fsq_lm10`）可单独启用 `VOXCPM_DIT_QC=cpu_q4 VOXCPM_DIT_QC_SCOPE=mlp`，须核对 `q8_copy=21`、转精度计数全零并复验同配置 L4 和开环。
VoxCPM1.5 官方 DiT 不走蒸馏版的精度保护，同样的参数会把全部 MLP 降为 Q4_0，官方版用 `VOXCPM_DIT_QC=off`。

## 在役配置与日志

以下配置用于 SM6650 和 QCS8550 的 `tts-bin`。在设备端运行 L4、克隆合成和测速时使用同一组变量。若通过 SSH 或 ADB 启动，把变量放进远端命令。L2 工具默认关闭 prefill 影子，在设置这些变量前单独运行。

```bash
unset VOXCPM_PREFILL_QC_LAYERS VOXCPM_LM_QC_LAYERS VOXCPM_DIT_QC_LAYERS
export VOXCPM_PREFILL_QC=cpu_q8 VOXCPM_PREFILL_QC_SCOPE=all
export VOXCPM_LM_QC=cpu_q4 VOXCPM_LM_QC_SCOPE=mlp
export VOXCPM_DIT_QC=cpu_q4 VOXCPM_DIT_QC_SCOPE=mlp   # 官方 DiT 改为 off，保留 F16 分组时按上文设置
```

保存标准输出和标准错误，在日志中查找 `QC 影子派生`。下表按 VoxCPM-0.5B 在役文件 `voxcpm1-0.5b-distill-unified-q4_0.gguf` 和源码选取范围推算，假设没有层过滤且所有候选均派生成功。

| 阶段 | 选中的矩阵 | VoxCPM-0.5B 预期日志 |
|---|---|---|
| Prefill 双 LM | 每层 4 个注意力投影和 3 个 SwiGLU 投影 | `[BaseLM] q8_copy=168`，`[ResLM] q8_copy=42` |
| Prefill FeatEncoder | 每层 7 个投影，加输入投影和到 LM 的投影 | `[FeatEnc] q8_copy=30` |
| LM 单步 | 每层 gate、up、down，注意力沿用原权重 | `[BaseLM] q8_to_q4=72`，`[ResLM] q8_to_q4=18` |
| 蒸馏 DiT | 仅第 1～3 层的 gate、up、down | `[LocDiT]` 中 `q8_copy=9`，`q4_copy`、`q8_to_q4`、`f16_to_q4`、`f16_to_q8` 全为 0 |

VoxCPM1.5 的 ResidualLM 和 FeatEncoder 各为 8 层，BaseLM 不变。下表为 QCS8550 2026-12-20 的 L4 实测日志，与按同一选取规则的推算逐项一致。

| 阶段 | VoxCPM1.5 实测日志（默认 `q4_0` 蒸馏版） |
|---|---|
| Prefill 双 LM | `[BaseLM] q8_copy=168`，`[ResLM] q8_copy=56` |
| Prefill FeatEncoder | `[FeatEnc] q8_copy=58` |
| LM 单步 | `[BaseLM] q8_to_q4=72`，`[ResLM] q8_to_q4=24` |
| DiT | `[LocDiT] … 仅重排 Q8 MLP（候选=21）`，`QC 影子派生（request=cpu_q8 scope=mlp）：成功=21 … q8_copy=21 q8_to_q4=0 f16_to_q4=0 f16_to_q8=0` |
| DiT（全 F16，三开关全 off） | 无派生记录 |

`*_copy` 表示沿用原量化值并重排布局，`*_to_*` 表示改变精度。双 LM 各有两条汇总，按 `request` 和 `scope` 区分。DiT 先打印精度保护前的请求，再按 `request=cpu_q8 scope=mlp` 执行重排。只看到候选数还不能确认派生成功。

## 开关与范围

[合成入口](../inference/tts/tts_cli.h)和[运行时](../inference/src/seq-qc.cpp)共同决定下表默认值。显式设置优先。`off` 仅关闭对应阶段的副本，计算仍使用 GGUF 中的权重。

| 环境变量 | 可选值 | `tts-bin` 默认值 |
|---|---|---|
| `VOXCPM_PREFILL_QC` | `off` / `cpu_q8` | `cpu_q8` |
| `VOXCPM_PREFILL_QC_SCOPE` | `all` / `attn` / `mlp` / `enc` / `no_enc` | `all` |
| `VOXCPM_PREFILL_QC_LAYERS` | 如 `0,1,3` | 全层 |
| `VOXCPM_LM_QC` | `off` / `cpu_q4` / `cpu_q8` | `cpu_q4` |
| `VOXCPM_LM_QC_SCOPE` | `all` / `attn` / `mlp` | `mlp` |
| `VOXCPM_LM_QC_LAYERS` | 如 `0,1,7` | 全层 |
| `VOXCPM_DIT_QC` | `off` / `cpu_q4` / `cpu_q8` | `cpu_q4` |
| `VOXCPM_DIT_QC_SCOPE` | `all` / `attn` / `mlp` | `mlp` |
| `VOXCPM_DIT_QC_LAYERS` | 如 `1,2,3` | 全层 |

- `attn` 选 q、k、v、o，`mlp` 选 gate、up、down。Prefill 的这两个范围只作用于双 LM。`enc` 只选 [FeatEncoder](../inference/src/feat-encoder.cpp)，`no_enc` 只选双 LM 的全部层内投影，`all` 包含两者。
- 层号从 0 开始，用英文逗号分隔，不加空格。各模型按自己的层号匹配。例如 `VOXCPM_LM_QC_LAYERS=7` 在 VoxCPM-0.5B 上只命中 24 层的 BaseLM，6 层的 ResidualLM 不命中；VoxCPM1.5 的 ResidualLM 为 8 层，层号 7 会同时命中两者。层过滤不会排除已入选的顶层投影。
- `VOXCPM_DIT_FMLAL=off` 关闭五列与九列 F16 内核，九列 I8MM 由 [VOXCPM_DIT_MATMUL9](../inference/README.md#dit-九列矩阵乘法) 独立选择，不改变影子精度。
- `VOXCPM_DIT_ROW_SPLIT` 控制五列与九列内核的[输出行分配](../inference/README.md#输出行按核加权voxcpm_dit_row_split)，影响耗时，不改变数值和影子精度。

## 蒸馏 DiT 的精度保护

本节的实验数据来自 VoxCPM-0.5B 蒸馏模型；保护逻辑对 VoxCPM1.5 蒸馏版同样生效（8 层 → 第 1～7 层 21 个 Q8_0，65 个二维权重中 44 个 F16），QCS8550 已实测 `q8_copy=21`。VoxCPM1.5 官方 DiT 走通用派生路径：`cpu_q4 + mlp` 会把 8 层的 24 个 MLP 矩阵降为 Q4_0，这正是下段实验否决过的降精度；`cpu_q8` 则按文件类型重排或升为 Q8_0。官方版默认 `off`。

[旧版实验](quantization-qa.md#42-第-0-层-mlp-的-q4-重量化2026-12-18)中，全部 MLP 转 Q4 后，固定输入回放中索引 49 的余弦相似度降至 0.536282。只保护第 0 层仍有其他帧偏差较大。[保留文件精度](quantization-qa.md#43-蒸馏-dit-精度保护)后，同一索引达到 0.999984。这是单句诊断结果，不能用作通用验收门槛。

[保护逻辑](../inference/src/dit-qc.h)只适用于蒸馏模型。下表按在役文件、未指定层号列出[实际派生范围](../inference/src/unified-cfm.cpp)。

| 请求 | 范围 | 结果 |
|---|---|---|
| `cpu_q4` | `mlp` 或 `all` | 只重排已有的 9 个 Q8_0 矩阵 |
| `cpu_q4` | `attn` | 无候选，沿用原权重 |
| `cpu_q8` | `mlp` | 同样只重排这 9 个矩阵 |
| `cpu_q8` | `attn` | 对照实验，将 16 个注意力矩阵转为 Q8_0 |
| `cpu_q8` | `all` | 全 Q8 对照，重排 9 个 Q8_0，另将 26 个 F16 转为 Q8_0 |

在役 VoxCPM-0.5B 蒸馏 DiT 共有 37 个二维权重，其中 28 个 F16、9 个 Q8_0；VoxCPM1.5 蒸馏 DiT 为 65 个二维权重，44 个 F16、21 个 Q8_0。通用派生代码收集除两个 `cfg_mlp` 之外的候选矩阵，`cfg_mlp` 始终保留 F16。纯 FP16 文件或 `--keep-f16 dit` 导出的候选在精度保护路径下没有可重排的 Q8_0，派生被跳过。官方非蒸馏版不走这条保护路径。

## 内存与执行顺序

1. [WeightStore](../inference/src/weight-store.cpp) 持有原权重。[推理引擎](../inference/tts/tts_engine.cpp)先准备双 LM 的 RoPE 等派生张量，再浅拷贝层表。提前拷贝会遗漏 RoPE 指针，可能导致注意力计算异常和停止失效。
2. [派生实现](../inference/src/seq-qc.cpp)筛选类型、形状和范围，要求 `ne[0]` 是 32 的倍数、`ne[1]` 是 4 的倍数。副本写入模型独立的 CPU REPACK 权重缓冲区，供 I8MM 内核使用。原始 Q4_0 即使请求 Q8 也保持 Q4_0。
3. Prefill 与单步副本可同时占用内存。Prefill 结束后，引擎在构建 AR 图前释放双 LM 和编码器的序列副本，日志显示 `[mem] prefill 影子已释放`。双 KV、单步和 DiT 副本继续保留。评估内存时分别记录峰值和解码阶段占用。

## 设备复验

- **缺少派生日志**时先检查开关、层号、I8MM 编译支持和 CPU REPACK 缓冲区。x86 主机会跳过派生。QCS8550 还要确认实际加载了同一构建的 `libggml-cpu.so.0` 及其链接目标。
- **换板、重建或改配置**后，按 [QCS8550](../inference/README.md#qcs8550-l4-对拍) 或 [SM6650](../inference/README.md#sm6650-部署与合成) 的命令跑 L4。须同时满足 cond0 校验通过、首帧 mu cos ≥ 0.999、stop 正常触发。未通过的配置，其音频和 RTF 均无效。
- **改动 DiT** 时，首帧 mu 只能验证 DiT 的输入。按[专项验收](quantization-qa.md#67-蒸馏-dit-专项验收)回放同源蒸馏参考并检查全部录制帧。
- **比较性能**时，每次只改一个变量。两组分别通过 L4 后再做[克隆合成 A/B](quantization-qa.md#33-比较两组性能)。保留默认 `VOXCPM_KV_MAX_LEN`，收缩 KV 容量可能改变浮点结果。
