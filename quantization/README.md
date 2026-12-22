# quantization —— VoxCPM1.5 统一 GGUF 离线量化与质量保障

从同源 FP16 GGUF 生成混合精度 GGUF，按[量化验收标准](../docs/quantization-qa.md)验证文件和模型精度。以下命令在 `quantization/` 目录执行，默认验收 [VoxCPM1.5 CFG 蒸馏版](../README.md#1-导出模型和分词器)。

> L0 通过，L1 有 13/15 项通过，`lm_hidden` 和 `seam_fsq` 超差。主机 L2 已能运行，按原门槛未通过。默认量化版也未通过 L4，见[验收快照](#验收快照)。

| 版本 | GGUF 张量数 | Q4_0 / Q8_0 / F16 | FP16 → 量化后大小 |
|---|---:|---:|---:|
| VoxCPM1.5 蒸馏版（k12_single_v1，当前目标） | 583 | 16 / 313 / 254 | 1615.00 → 890.95 MiB |
| VoxCPM1.5 官方版 | 579 | 16 / 313 / 250（dry-run 推算，未生成） | 约 1611 MiB → 约 887 MiB |

另有两份 [FP16 分组实验](#lm10-选层依据)候选已通过 L0、L1 和主机 L2，原默认产物保持不变。其中 `dit_fsq_lm10` 保留 DiT、FSQ 与 10 个 Base LM 层的 F16 权重，大小 1,103.76 MiB，已通过主机、[QCS8550 的 L4](../docs/architecture.md#74-qcs8550-复测记录voxcpm152026-12-20)以及 [SM6650 的 L2 和 L4](../docs/architecture.md#76-sm6650-复测记录voxcpm152026-12-22)。

## 目录结构

```text
├── quantize.cpp              # 离线量化 CLI：参数解析、GGUF 读写与统计；
│                             #   策略/布局/内核调用 src/ 的 quantization_core
├── src/                      # quantization_core（静态库，CLI 与 CTest 共用）
│   ├── tensor_layout.{h,cpp} #   张量名识别、3D 折叠、形状回退判定、量化计划
│   ├── quant_policy.{h,cpp}  #   目标类型选择、--keep-f16 分组、单张量最终决策 decide_tensor
│   └── quant_kernel.{h,cpp}  #   F16↔F32 转换、按行并行量化
├── include/voxcpm/common.h   # 公共宏 / Error / GGUF+ggml 智能指针
├── third_party/ggml/         # vendored ggml（量化算法实现，纯 CPU 流程）
├── tests/                    # 快速单元测试（见下文「快速测试」，CTest 默认随构建编译）
│   ├── cpp/                  #   策略 / DiT / keep-f16 / 布局 / 数值 / 并行（7 个 CTest 项）
│   ├── fixtures/             #   VoxCPM1.5 蒸馏版 583 张量静态清单及其生成脚本
│   ├── python/               #   L0/L1 校验纯函数单测（unittest）
│   └── integration/          #   微型 GGUF + 真实 CLI 集成测试
├── validate_block_level.py   # L0：全文件反量化 vs fp16，格式理论上界 + 结构断言
├── validate_prefill_q4_0.py  # L1 主验收轨：真实录制输入双轨（硬断言 + 压力轨）
├── validate_base_lm_q4_0.py  # L1 辅：Base LM 单步（T_past×链式 2 步 vs 原仓 fp32）
├── validate_residual_lm_q4_0.py # L1 辅：Residual LM 单步（residual_hidden/mu/KV）
├── validate_feat_encoder_q4_0.py# L1 辅：Feat Encoder mock×10 + 真实录制开环
├── validate_fsq_steps.py     # 固定录制输入，诊断整段 FSQ 和 mu
├── run_qa.sh                 # QA 链一键回归（fp16 自对照 → L0 → L1 主验收 → 单步辅验 → L2，SKIP_L2=1 跳过 L2）
└── run_tests.sh              # 快速测试入口（CTest + Python 单测 + 集成测试，与 QA 链分开报告）
```

## 构建

依赖：CMake ≥ 3.14，支持 C/C++17 的编译器（量化为纯 CPU 流程，无需 GPU backend）。

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_OPENMP=OFF
cmake --build build --target quantize -j$(nproc)   # 产物 build/quantize
cmake --build build -j$(nproc)                     # 连同快速单元测试（BUILD_TESTING 默认 ON）
```

> `GGML_OPENMP=OFF` 必须显式给出：本机的 CMake OpenMP 探测会找到
> `/usr/lib/llvm-10/lib/libomp.so`（链接期可用），但该目录不在 loader 默认
> 搜索路径，运行期报 `libomp.so: cannot open shared object file`。quantize 的
> 并行走 `std::thread`（`--threads`），不依赖 ggml 的 OpenMP 路径，关掉无影响。

## 量化

```bash
# F16 → 在役 q4_0 策略产物（以 VoxCPM1.5 蒸馏版为例）
./build/quantize \
    --input ../models/voxcpm1.5-0.5b-distill-unified-fp16.gguf \
    --output ../models/voxcpm1.5-0.5b-distill-unified-q4_0.gguf \
    --threads 8

./build/quantize --input ... --type q8_0 --output ...   # Q8_0 基础策略，仍保留 DiT 精度规则
./build/quantize --input ... --type q4_0 --dry-run      # 只出统计不写文件
```

| 参数 | 说明 | 默认 |
|---|---|---|
| `--type {q4_0\|q8_0}` | 基础量化类型，日常验收使用 `q4_0` | `q4_0` |
| `--keep-f16 dit,fsq,enc-proj,base-23` | 仅用于 q4_0。可选 DiT、FSQ 两个投影、编码器输出投影、Base LM 指定层（从 0 计），组名用逗号分隔 | 空 |
| `--threads INT` / `--dry-run` | 并行线程 / 只统计 | 4 / 关 |

## 在役量化策略

下表按默认 `q4_0` 策略列出，详见 [quant_policy.cpp](src/quant_policy.cpp)。`q8_0` 模式将普通卷积的基础类型改为 Q8_0，DiT 保护规则不变。

| 匹配 | 类型 |
|---|---|
| AudioVAE 专属：`.bias`/`.alpha`/depthwise(7×1×C) | F16 |
| 通用保留组：`stop*`、1D、`.bias`/`.alpha`、`*_norm.weight`、`special_token` | 原样透传 |
| DiT 第 1～7 层的 SwiGLU MLP（21 个矩阵） | Q8_0 |
| DiT 其余二维矩阵（含第 0 层 MLP） | F16 |
| `embed_tokens` / `base_lm.*` / `residual_lm.*` / `feat_encoder.*` / `fsq_layer.*` / 各 `*_proj` / `enc_to_lm_proj` | **Q8_0** |
| AudioVAE 转置卷积（`decoder.model.{N}.block.1.weight`，3D 折叠 2D `[K*Cout, Cin]`） | Q8_0 |
| AudioVAE 普通卷积核（3D 折叠 2D，行宽整除 32；折叠失败降级 F16） | Q4_0 |

**3D 折叠**：ggml 按行（ne[0]）分块量化，3D 卷积核直接量化会导致行宽（K）
不整除块大小。折叠是纯 reshape，反量化后扁平元素序与原 F16 完全一致；折叠后行宽
不整除 32 的走形状兜底（regular conv 降级 F16，其余原样保留并计入 `skipped_for_shape`）。

表中只统计 GGUF 文件。设备端的[影子权重](../docs/shadow-weights.md)在加载后派生。蒸馏版 DiT 仅重排已有的 21 个 Q8_0 矩阵，官方版 DiT 影子关闭。保留 F16 分组的候选须关闭 DiT、Prefill 和 LM 三个影子开关。

DiT 层保护沿用[架构决策 D4](../docs/architecture.md#8-设计决策记录)，仍须在 1.5 上重新校准。L0 核对全文件，L1 覆盖 prefill 和首步衔接。DiT 与 AudioVAE 的数值验证见[量化 QA](../docs/quantization-qa.md)。

量化器只支持 VoxCPM1.5 统一 GGUF 的命名与布局。历史实验及门槛校准依据见[量化 QA](../docs/quantization-qa.md)，复现已移除的实验需使用历史版本。

## 质量保障（QA 链）

```bash
cd ../model-export && source .venv/bin/activate && cd ../quantization
./run_qa.sh                 # 默认验收 VoxCPM1.5 蒸馏产物
SKIP_L2=1 ./run_qa.sh       # 仅检查量化时显式跳过 L2（日志标明"L2 未运行"）
# 仅诊断候选时使用 ./run_qa.sh 路径/候选-q4_0.gguf --report-only
```

主验收轨失败时脚本立即退出。用 `--report-only` 可继续诊断后续环节。单步辅验后，脚本只从 `../inference/build-host/examples/` 查找 `voxcpm-prefill-forward`，未构建时跳过主机 L2，不回退到旧的 `build/`。`SKIP_L2=1` 在任何情况下都跳过并显式打印原因。可显式设置 `PREFILL_BIN` 指定其他可执行文件（相对路径以调用目录为准，无效则报错）。`--report-only` 只传给 L0 和 L1 主脚本，结构检查仍可能失败。主机 QA 不验证 ARM 影子派生，部署前按[设备复验流程](../docs/quantization-qa.md#3-设备复验与测速)检查日志并跑同配置 L4。

| 脚本 | 层 | 口径 |
|---|---|---|
| `validate_block_level.py` | L0 | 全文件逐张量反量化 vs fp16：Q8_0 ≤ amax·(1/254+2⁻¹¹)、Q4_0 ≤ amax·(1/8+2⁻¹¹) 理论上界（含 fp16 scale 舍入项）+ F16 保留组逐字节一致 + 类型直方图结构断言 |
| `validate_prefill_q4_0.py` | L1 | **主验收轨（验收结论唯一来源）**：真实录制输入 `../assets/mock/prefill.npz`（VoxCPM1.5 录制为 T=141，text 119 / audio 22），8 个中间量 + 2 组 KV + 5 项首步衔接硬断言，相对判据（rel × 参考幅值 + 10% 灾难护栏，见 QA 文档 §6.1）；压力轨（mock randn 分布外，信息级 + 结构断言）；`--gguf fp16.gguf` 自对照应全零 |
| `validate_base_lm_q4_0.py` | L1 辅 | Base LM 单步（T_past ∈ {0,10,50,100} × 链式 2 步 vs 原仓 fp32） |
| `validate_residual_lm_q4_0.py` | L1 辅 | Residual LM 单步（同协议，residual_hidden/mu/KV） |
| `validate_feat_encoder_q4_0.py` | L1 辅 | Feat Encoder mock ×10 + 真实录制开环（`lm_steps.npz`） |

新量化方案的决策流程（QA §6.5/§8）：`--report-only` 看全门槛画像 → 硬断言验收 →
采纳/回退并记录，门槛不按结果反向凑。

## 快速测试

不依赖真实权重、`assets/mock/` 与设备的单元测试，定位四类故障：哪个张量选错精度或哪条保护规则失效、卷积核折叠是否改变元素序、并行量化是否漏行或结果不稳定、QA 是否接受错误产物或拒绝合法候选。**快速测试通过不改变模型验收结论**，数值验收按 [L0～L4 验收流程](../docs/quantization-qa.md)执行；改 `src/` 或 `quantize.cpp` 后须另做重构前后产物的 `cmp` 与同源 `run_qa.sh` 复核。

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_OPENMP=OFF   # BUILD_TESTING 默认 ON，连同 tests/ 一起编译
cmake --build build -j$(nproc)
cd ../model-export && source .venv/bin/activate && cd ../quantization
./run_tests.sh                 # 三组全跑；--cpp / --python / --integration 可组合；--build 先配置构建
```

| 组 | 入口 | 依赖 | 实测耗时 | 覆盖 |
|---|---|---|---:|---|
| C++ | `ctest`（`build/`） | 本工程 ggml 0.9.7、Threads | 7 项共 0.1 s | 583 张量静态清单逐项核对 `decide_tensor` 的类型与布局（含互换两层期望类型的反例自检）、DiT 21/44、8 种 `--keep-f16` 分组直方图与非法组拒绝、折叠/回退表与折叠前后逐字节一致、L0 上界内的量化数值与逐块断言、分块边界 × 线程数与单次参考逐字节一致；独立进程验证 NaN/Inf 拒绝路径 |
| Python | `python -m unittest discover -s tests/python -v` | model-export 的 uv 环境 | 49 项约 1 s | `expected_histograms`、`checked_f16_groups`（含直方图正确但精度互换的反例）、`count_distill_extra`、L0 保留组/量化组/名称集合/report-only、L1 `gate_verdict` 三条合取与闭区间边界、`grid_flips` 与 `exact_flips` |
| 集成 | `python -m unittest discover -s tests/integration -v` | 已构建的 `build/quantize`、同一 uv 环境 | 15 项约 0.4 s | 微型 GGUF（138 张量，真实命名）经真实 CLI 的默认/q8_0/`--keep-f16 dit,fsq` 产物对照手写预期；dry-run 不动哨兵文件且统计与实跑一致；线程 1/8 产物逐字节相同；架构字段保留；参数/格式报错均为退出码 1 |

静态清单 `tests/fixtures/voxcpm15_distill_manifest.h` 由 `gen_voxcpm15_manifest.py` 按本页策略表独立推算（并与在役产物交叉核对 583/583 一致），模型更新后重新生成并复核；禁止用量化器输出覆盖。

**异常输入处理**（2026-12-21）

- 浮点权重出现 NaN 或正负无穷大时，CLI 报告张量名和首个异常元素的扁平索引（从 0 开始），退出码为 1。F16 透传及 dry-run 同样检查。L1 的非有限误差、参考幅值或 Pearson 均判失败。
- DiT 层号必须为规范正整数才能命中 SwiGLU 量化规则。DiT 与转置卷积使用完整后缀匹配。线程数和层号拒绝非数字尾缀、空项与溢出。
- 极小幅值块仍可能因 Q8_0 scale 落入 FP16 次正规区而超过逐块相对误差上界。L0 继续按整张量检查。

<a id="验收快照"></a>

## 验收快照

以下记录 VoxCPM1.5 各产物在对应录制批次上的结果。

### dit-qat 冒烟候选（2026-12-20，链路验证，不代表 QAT 质量）

[dit-qat](../dit-qat/README.md#06-导出与推理链路p-smoke2026-12-20) 的 40 步冒烟检查点经 model-export 显式路径导出后量化，只有 DiT 第 1～7 层的 21 个 Q8_0 矩阵与在役不同。`voxcpm1.5-0.5b-distill-qat-P-smoke-q4_0.gguf`（16 / 313 / 254，890.95 MiB）：非 DiT 492/492 张量与默认 `q4_0` 逐字节一致，L0 通过（最差值同在役），L1 13/15 同在役，主机 L2 2 项 FAIL 同在役。`…-qat-P-smoke-fsq_lm10-f16-q4_0.gguf`（`--keep-f16 fsq,base-3,base-7,base-9,base-13,base-16,base-18,base-19,base-20,base-21,base-23`，16 / 241 / 326，1025.01 MiB）：非 DiT 与 `dit_fsq_lm10` 候选逐字节一致，主机与 QCS8550 L2 均 PASS，L4 通过（QCS8550 frame0 mu cos 0.999239）。`record_distill_dit --check --layout P` 对两份产物均识别布局 P 并逐张量同源。

### VoxCPM1.5 蒸馏产物（2026-12-20，L0 通过，L1、主机 L2 未通过）

产物 `../models/voxcpm1.5-0.5b-distill-unified-q4_0.gguf`（583 张量 = 官方 579 + `dit.cfg_mlp.*` 4；
**16 Q4_0 + 313 Q8_0 + 254 F16**，1615.00 → 890.95 MiB），fp16 基准为同日导出的
`voxcpm1.5-0.5b-distill-unified-fp16.gguf`，学生检查点 `k12_single_v1/final`（sha256 `0b5c9f2e…`）。
环境：torch 2.15.0+cu132 / transformers 5.27.1，`prefill.npz` T=141（text 119 / audio 22，sha256 `e0ccb978…`），
两次同机重录的 `prefill.npz` 逐位一致。当时采用 128 帧录制，重录间曾观察到 116～128 帧。旧工具未向原仓显式传入生成种子，原仓会重新抽取种子。修复后的复测见[导出回归记录](../model-export/README.md#导出回归记录)。
复现命令见[主机回归](../docs/quantization-qa.md#1-主机回归)。

| 环节 | 实测 |
|---|---|
| 量化溯源 | 当前源码重建 `quantize`，`--dry-run` 统计（583 / 329 量化 / 254 保留，shape 跳过 0）与按规则逐张量推算一致 |
| fp16 自对照哨兵 | 主验收轨 15 项全零 ✔（max\|Δ\|=0、r=1.00000，FSQ 翻转 0/1024） |
| L0 块级 | **通过 ✔**：Q4_0 最差 rel 6.305%（界 12.67%）@ `audio_vae.decoder.model.1.weight`；Q8_0 最差 4.076e-3（界 4.470e-3）@ `feat_encoder.encoder.layers.4.self_attn.q_proj.weight`；254 保留组逐字节一致 |
| embed_tokens 块级 | max\|Δ\|=1.776e-3、max\|Δ\|/amax=3.90e-3；主幅值行 cos min=0.999913（71802 行），近零行 1646 |
| L1 主验收轨 | **13/15 项通过**。`lm_hidden` 相对误差 2.82e-2，`seam_fsq` 相对误差 3.71e-2、Pearson 0.99790，均未通过。其余项中 `seam_mu` 占用上限的 94%。 |
| Base LM 单步 | raw 1.437e-1 / r=0.99994；fsq 5.334e-2（信息参考线 1/27≈3.7e-2，**超出**，同属 FSQ 格点翻转）、stop 2.093e-1、kv 3.710e-2 |
| Residual LM 单步 | res 2.099e-2 / r=0.99999；mu 2.094e-2 / r=0.99998；kv 2.339e-2 |
| Feat Encoder | mock curr_embed 7.240e-3 / r=0.99996；真实开环 128 步 curr_embed min cos 0.99993（≥0.999）、feat_out min cos 0.99998 |
| L2 / L4 | 主机 L2 默认量化版的 `lm_hidden` 和 `residual_hidden` 超差，同源 FP16 的 `feat_encoder_out` 超差。默认量化版 L4 首帧 mu cos 在主机为 0.998857，在 QCS8550 为 0.998910，均低于 0.999。 |

### lm10 选层依据

2026-12-20 的 FP16 分组消融实验用同一批 `prefill.npz` 和固定的[验收门槛](../docs/quantization-qa.md#61-l1-真实输入主验收)筛选 `--keep-f16` 组合。
`dit_fsq_lm10` 保留整个 DiT、FSQ 输入和输出投影，以及 Base LM 第 **3、7、9、13、16、18、19、20、21、23** 层的 F16 权重。层号从 0 开始，每层包含 4 个注意力矩阵和 3 个 MLP 矩阵。

1. **固定 DiT 全 F16**。仅恢复 DiT 时，L1 的 `lm_hidden` 和 `seam_fsq` 仍超差，主机 L2 也未通过。再组合测试 FSQ、编码器输出投影（`enc-proj`）、第 23 层和第 22～23 层，均未同时通过 L1 与主机 L2。
2. **扩大保留范围**。固定 FSQ 为 F16，逐步向前扩展 Base LM 连续尾层。首个同时通过 L1 与主机 L2 的连续尾段是第 2～23 层（`lm22`）。
3. **逐层改回 Q8_0**。从 `lm22` 出发，每轮分别尝试将一个保留层改回 Q8_0。CUDA FP32 初筛先排除 L1 中间量或首步超差的组合，再选预填末位与首步 FSQ 格点变化总数最少的组合。若并列，选择各项相对误差占上限比例的最大值较小者。
   依次改回 Q8_0 的层为 **4、5、22、11、17、12、14、15、10、2、8、6**。剩余 10 层中，再单独改回任一层都未通过初筛。

| F16 保留范围 | 大小（MiB） | `lm_hidden` 相对误差 | `seam_fsq` 相对误差 | FSQ 格点变化（预填末位 / 首步） | L1 / 主机 L2 |
|---|---:|---:|---:|---:|---|
| 仅 DiT | 969.70 | 2.82% | 3.71% | 4 / 13 | 失败 / 失败 |
| DiT + FSQ + `lm22` | 1,264.07 | 1.72% | 1.35% | 2 / 3 | 通过 / 通过 |
| DiT + FSQ + `lm10` | 1,103.76 | 1.74% | 1.54% | 2 / 4 | 通过 / 通过 |

两项相对误差上限依次为 1.91%、2.05%，Pearson 下限依次为 0.999、0.998。格点变化按 `fsq_layer.out_proj` 输入与同源 FP16 的差异计数，每处各 256 个潜变量。
两份候选均通过 L0、L1 全部 15 项、单步辅验和主机 L2。`lm10` 节省 160.31 MiB，`lm22` 在同批 127 步辅助回放中的格点变化更少（287 次，`lm10` 为 461 次）。

**适用范围**。贪心搜索未证明全局最优，选层和复验共用同一批录制，存在过拟合风险。其余层可用 Q8_0 的结论仅限于该组合在这批输入上通过既定门槛，不能据此推断任意文本上的语音质量无损。

完整组合表与复现命令见 Git 历史中的实验原文，可用 `git show 2fb5c51:docs/precision-voxcpm15-20261220.md` 查看。
