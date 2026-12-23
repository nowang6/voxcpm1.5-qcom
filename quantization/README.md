# quantization —— VoxCPM1.5 统一 GGUF 离线量化与质量保障

从同源 FP16 GGUF 生成混合精度 GGUF，按[量化验收标准](../docs/quantization-qa.md)验证文件和模型精度。以下命令在 `quantization/` 目录执行，默认验收 [VoxCPM1.5 CFG 学生模型](../README.md#1-导出模型和分词器)。

> 基础策略 `q4_0` 的 L0 通过，L1 有 13/15 项通过，`lm_hidden` 和 `seam_fsq` 超差。主机 L2 已能运行，按原门槛未通过。默认量化版也未通过 L4，见[验收快照](#验收快照)。

| 版本 | GGUF 张量数 | Q4_0 / Q8_0 / F16 | FP16 → 量化后大小 |
|---|---:|---:|---:|
| VoxCPM1.5 CFG 单分支模型（k12_single_v1，当前目标） | 583 | 16 / 313 / 254 | 1615.00 → 890.95 MiB |
| VoxCPM1.5 官方版 | 579 | 16 / 313 / 250（dry-run 推算，未生成） | 约 1611 MiB → 约 887 MiB |

另有两份 [FP16 分组实验](#lm10-选层依据)候选已通过 L0、L1 和主机 L2，原默认产物保持不变。其中 `dit_fsq_lm10` 保留 DiT、FSQ 与 10 个 Base LM 层的 F16 权重，大小 1,103.76 MiB，已通过主机、[QCS8550 的 L4](../docs/architecture.md#74-qcs8550-复测记录voxcpm152026-12-20)以及 [SM6650 的 L2 和 L4](../docs/architecture.md#76-sm6650-复测记录voxcpm152026-12-22)。

[单矩阵实验 mat19](#base-lm-矩阵级混合精度) 将 Base LM 保留 F16 的层内投影从 70 个降至 19 个，比 `lm10` 节省 100.66 MiB，已通过主机及 QCS8550 L4，语音质量待评测。

## P-full + A12 常规部署

使用 QAT 学生 `P-full/final` 的同源 FP16（`$QAT_FULL_FP16`），按[根目录构建命令](../README.md#2-量化模型)运行。需要 model-export 的 uv 环境、原始 AudioVAE、分词器和 `/data/datasets/cfg-distill/voxcpm1.5/k12-manifest/manifests/train.jsonl` 指向的录音。构建只读取 64 条校准录音。复现实验的 256 条验证录音不参与编码。

构建器支持 `--device auto|cpu|cuda`（自动优先 CUDA）、`--manifest`（清单目录）、`--audiovae`（权重文件）和 `--cache`（同一文件系统的 P-full + A12）。当输入和缓存摘要都匹配时，直接硬链接复用，无需校准数据。设备或工具链差异可能改变编码字节，摘要不同会中止发布。

仓库根目录的 `bash scripts/e2e.sh` 从 `config/model-defaults.env` 读取 `CFG_DEPLOY_BUILDER`，默认用 `gptq149_a12_pfull`，复用 `models/$CFG_DEPLOY`。显式 `BUILDER=gptq149_a12` 回退原版 `$CFG_A12`。可用 `GPTQ_DEVICE`、`GPTQ_MANIFEST` 和 `GPTQ_AUDIOVAE` 覆盖构建参数。没有校准数据和缓存时，可显式选用 `BUILDER=lm10 bash scripts/e2e.sh`，在 CPU 上构建独立的 `dit_fsq_lm10`。基础策略回归使用 `BUILDER=quantize`。`Q4_MODEL` 只指定输出名。各路径都要通过主机 QA 才会发布，后续自动部署会清空设备工作目录。

[部署脚本](build_gptq149_a12_pfull.py)核对 FP16、临时 mat19 及最终文件的 SHA-256，输出已存在时退出。其他检查点或不同编码用[实验流程](q8-gptq-refine-results.md#复现)独立验收。仅运行 `quantize --keep-f16` 只能确定精度分组，无法生成 GPTQ 编码。无参数 `run_qa.sh` 仍检查基础 `q4_0`，验收部署模型时显式传入 `../models/$CFG_DEPLOY`。缓存只接受最终摘要 `ba2be68c…`，命中时不读 FP16，摘要不符时打印说明后重新构建；该摘要钉住了 149 个 GPTQ 编码投影与原版 A12 逐字节一致的结果。根目录 `scripts/e2e.sh` 在 `models/$FP16_MODEL` 已存在时跳过导出与对拍。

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
│   ├── fixtures/             #   VoxCPM1.5 CFG 单分支模型 583 张量静态清单及其生成脚本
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
# F16 → 在役 q4_0 策略产物（以 VoxCPM1.5 CFG 单分支模型为例）
./build/quantize \
    --input ../models/voxcpm1.5-0.5b-cfg-k12_single_v1-fp16.gguf \
    --output ../models/voxcpm1.5-0.5b-cfg-k12_single_v1-q4_0.gguf \
    --threads 8

./build/quantize --input ... --type q8_0 --output ...   # Q8_0 基础策略，仍保留 DiT 精度规则
./build/quantize --input ... --type q4_0 --dry-run      # 只出统计不写文件
```

| 参数 | 说明 | 默认 |
|---|---|---|
| `--type {q4_0\|q8_0}` | 基础量化类型，日常验收使用 `q4_0` | `q4_0` |
| `--keep-f16 dit,fsq,enc-proj,base-23` | 仅用于 q4_0。可选 DiT、FSQ 两个投影、编码器输出投影、Base LM 指定层（从 0 计）或[单个投影](#base-lm-矩阵级混合精度)，组名用逗号分隔 | 空 |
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

表中只统计 GGUF 文件。设备端的[影子权重](../docs/shadow-weights.md)在加载后派生。CFG 单分支模型 DiT 仅重排已有的 21 个 Q8_0 矩阵，官方版 DiT 影子关闭。保留 F16 分组的候选须关闭 DiT、Prefill 和 LM 三个影子开关。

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
| C++ | `ctest`（`build/`） | 本工程 ggml 0.9.7、Threads | 7 项共 0.1 s | 583 张量静态清单逐项核对 `decide_tensor` 的类型与布局（含互换两层期望类型的反例自检）、DiT 21/44、9 种 `--keep-f16` 分组直方图与非法组拒绝、折叠/回退表与折叠前后逐字节一致、L0 上界内的量化数值与逐块断言、分块边界 × 线程数与单次参考逐字节一致；独立进程验证 NaN/Inf 拒绝路径 |
| Python | `python -m unittest discover -s tests/python -v` | model-export 的 uv 环境 | 74 项约 0.5 s | GPTQ149-A12 分层编码、校准集隔离、产物校验与防覆盖、Q8_0 尺度搜索与误差约束、`expected_histograms`、`checked_f16_groups`（含直方图正确但精度互换的反例）、`count_distill_extra`、L0 保留组/量化组/名称集合/report-only、L1 `gate_verdict` 三条合取与闭区间边界、`grid_flips` 与 `exact_flips` |
| 集成 | `python -m unittest discover -s tests/integration -v` | 已构建的 `build/quantize`、同一 uv 环境 | 17 项约 1.3 s | 微型 GGUF（138 张量，真实命名）经真实 CLI 的默认/q8_0/`--keep-f16 dit,fsq` 产物对照手写预期，单投影保护逐张量比对原始字节。dry-run 不动哨兵文件且统计与实跑一致；线程 1/8 产物逐字节相同；架构字段保留；参数/格式报错均为退出码 1 |

静态清单 `tests/fixtures/voxcpm15_distill_manifest.h` 由 `gen_voxcpm15_manifest.py` 按本页策略表独立推算（并与在役产物交叉核对 583/583 一致），模型更新后重新生成并复核；禁止用量化器输出覆盖。

**异常输入处理**（2026-12-21）

- 浮点权重出现 NaN 或正负无穷大时，CLI 报告张量名和首个异常元素的扁平索引（从 0 开始），退出码为 1。F16 透传及 dry-run 同样检查。L1 的非有限误差、参考幅值或 Pearson 均判失败。
- DiT 层号必须为规范正整数才能命中 SwiGLU 量化规则。DiT 与转置卷积使用完整后缀匹配。线程数和层号拒绝非数字尾缀、空项与溢出。
- 极小幅值块仍可能因 Q8_0 scale 落入 FP16 次正规区而超过逐块相对误差上界。L0 继续按整张量检查。

<a id="验收快照"></a>

## 验收快照

以下记录 VoxCPM1.5 各产物在对应录制批次上的结果。

### dit-qat-distill 冒烟候选（2026-12-20，链路验证，不代表 QAT 质量）

[dit-qat-distill](../dit-qat-distill/README.md#06-导出与推理链路p-smoke2026-12-20) 的 40 步冒烟检查点经 model-export 显式路径导出后量化，只有 DiT 第 1～7 层的 21 个 Q8_0 矩阵与在役不同。`voxcpm1.5-0.5b-cfg-qat-P-smoke-q4_0.gguf`（16 / 313 / 254，890.95 MiB）：非 DiT 492/492 张量与默认 `q4_0` 逐字节一致，L0 通过（最差值同在役），L1 13/15 同在役，主机 L2 2 项 FAIL 同在役。`…-qat-P-smoke-fsq_lm10.gguf`（`--keep-f16 fsq,base-3,base-7,base-9,base-13,base-16,base-18,base-19,base-20,base-21,base-23`，16 / 241 / 326，1025.01 MiB）：非 DiT 与 `dit_fsq_lm10` 候选逐字节一致，主机与 QCS8550 L2 均 PASS，L4 通过（QCS8550 frame0 mu cos 0.999239）。`record_distill_dit --check --layout P` 对两份产物均识别布局 P 并逐张量同源。

### P-full 部署候选（2026-12-22）

第二阶段 DiT 量化感知蒸馏的完整训练产物 `runs/P-full/final`（28,620 步，仅权重 + lr 1e-7 + 固定块尺度 + `--select_path alt`），详见[第二阶段记录](../dit-qat-distill/README.md#09-p-full-完整训练与部署2026-12-22)。DiT 走默认 P 布局（第 1～7 层 SwiGLU 21 个 Q8_0，其余 44 个 F16），上游分组与在役 `dit_fsq_mat19` 一致。

| 产物 | keep-f16 | Q4_0 / Q8_0 / F16 | 大小 | 与在役的差异 |
|---|---|---|---:|---|
| `voxcpm1.5-0.5b-cfg-qat-P-full-fsq_mat19.gguf` | mat19 去掉 `dit` 组 | 16 / 292 / 275 | 924.35 MiB | 21 个 DiT 矩阵（F16 → Q8_0），非 DiT 与 `dit_fsq_mat19` 逐字节一致 |
| `voxcpm1.5-0.5b-cfg-qat-P-full-fsq_mat19_gptq149_a12.gguf` | 同上 + GPTQ 编码 | 16 / 292 / 275 | 924.35 MiB | 21 个 DiT + 149 个 Base LM 投影（149 个编码投影与原版 A12 逐字节一致） |
| 对照 `voxcpm1.5-0.5b-cfg-k12_single_v1-fsq_mat19_pdit.gguf` | 同 mat19 | 16 / 292 / 275 | 924.35 MiB | 与 P-full 只差 21 个 DiT 矩阵（PTQ 权重） |

`run_qa.sh` 两份候选均通过 L0、L1 主验收轨、单步辅验和主机 L2（0 项 FAIL）。`dit_qat.ptq_replay --gguf` 对 91 个 DiT 张量字节对拍全通过，布局识别为 P（44 F16 / 21 Q8_0），前向值与伪量化一致。主机与 QCS8550 的 L2、L4 均通过（cond0 一致，首帧 mu cos 主机 0.999461、QCS8550 0.999377），板端 DiT 影子派生为 `q8_copy=21` 且转精度计数全 0。142 帧开环对冻结教师，QAT 优于同上游 PTQ（板端 mean 0.999943 对 0.999920，min 0.998634 对 0.998126）。板端 RTF 与原版 A12 的对比见[性能文档](../docs/performance-and-acceptance.md#p-full-部署候选)。P-full + A12 后续已完成[双板配对回归与 SM6650 困难集评分](../docs/performance-and-acceptance.md#双板流式推理验收)。

### VoxCPM1.5 蒸馏产物（2026-12-20，L0 通过，L1、主机 L2 未通过）

产物 `../models/voxcpm1.5-0.5b-cfg-k12_single_v1-q4_0.gguf`（583 张量 = 官方 579 + `dit.cfg_mlp.*` 4；
**16 Q4_0 + 313 Q8_0 + 254 F16**，1615.00 → 890.95 MiB），fp16 基准为同日导出的
`voxcpm1.5-0.5b-cfg-k12_single_v1-fp16.gguf`，学生检查点 `k12_single_v1/final`（sha256 `0b5c9f2e…`）。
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

### Base LM 矩阵级混合精度

`--keep-f16 base-N` 保留整层的 7 个矩阵。`base-N-q`、`base-N-k`、`base-N-v`、`base-N-o` 分别保留注意力的四个投影，`base-N-gate`、`base-N-up`、`base-N-down` 分别保留 MLP 的三个投影。层号从 0 起。同一层可以指定多个不同的投影，不能和该整层重复声明。其余 Base LM 投影仍为 Q8_0。L0 和 L1 按 GGUF 的 `quantize.keep_f16` 逐个检查矩阵类型及直方图。

以下命令从仓库根目录运行。实验候选保留 DiT 和 FSQ 的 F16 权重，推理时显式关闭三个影子开关。

```bash
source model-export/.venv/bin/activate
prefix=models/voxcpm1.5-0.5b-cfg-k12_single_v1
export FP16_GGUF="$prefix-fp16.gguf"
export VOXCPM_PREFILL_QC=off VOXCPM_LM_QC=off VOXCPM_DIT_QC=off
keep=dit,fsq,base-13-down,base-13-o,base-13-v,base-16-o,base-18-v,base-19-down,base-19-up,base-19-v,base-20-v,base-21-up,base-21-v,base-23-down,base-23-v,base-7-down,base-7-v,base-9-gate,base-9-k,base-9-up,base-9-v
model="$prefix-dit_fsq_mat19.gguf"
quantization/build/quantize --input "$FP16_GGUF" --type q4_0 --keep-f16 "$keep" --threads 8 --output "$model"
bash quantization/run_qa.sh "$model"
```

#### mat19 实验记录（2026-12-22）

从 `lm10` 保留的 70 个投影开始，每轮分别将一个 F16 矩阵改回默认 GGUF 中的 Q8_0。在 `prefill.npz` 上用 CUDA FP32 初筛，沿用 L1 相对误差、Pearson 和双 KV 门槛。首轮贪心路径依次优先选择节省字节多、末位与首步 FSQ 格点变化总数少、最大相对误差占门槛比例低的组合。最后剩余 19 个矩阵时，再单独量化一个都不能通过初筛。该路径未证明全局最优。
另外两轮搜索使用固定随机种子 42，从每轮排名最靠前的至多四个可行选择中抽取一个，分别留下 24 和 18 个 F16 矩阵。按保留矩阵总参数量折算，相对全 Q8_0 的 Base LM 分别增加 39.96 和 36.45 MiB，均高于 `mat19` 的 32.93 MiB。两组仅作初筛。

| Base LM 层号 | 保留 F16 的投影 |
|---|---|
| 7、23 | v、down |
| 9 | k、v、gate、up |
| 13 | v、o、down |
| 16 | o |
| 18、20 | v |
| 19 | v、up、down |
| 21 | v、up |

第 3 层的 7 个投影全部恢复为 Q8_0。Base LM 共 168 个层内投影，其中 149 个为 Q8_0。相对 `lm10` 改变的 51 个矩阵与默认 Q8_0 权重逐字节一致，其余 532 个张量与 `lm10` 逐字节一致。整文件 Q4_0 / Q8_0 / F16 为 16 / 271 / 296，大小从 1,103.76 降至 1,003.10 MiB。SHA-256 为 `9ae80f0c9847485b12e7aec86f14483d63c9c2a54893a461a941b3c9c4c9419a`。

`mat19` 通过 L0、L1 全部 15 项、单步辅验和主机 L2。`lm_hidden` 和 `seam_fsq` 相对误差分别为 1.37% 和 1.54%，预填末位和首步 FSQ 格点变化分别为 1 和 4。搜索与验收共用一批录制，存在过拟合风险，常规部署仍用 `lm10`。

主机 L4 首帧 mu cos 为 0.999461，128 帧停止。QCS8550 的 L2 和 L4 均通过，首帧 mu cos 为 0.999377，137 帧停止。两端 cond0 最大误差为 0。同期板端 `lm10` 为 0.999239，133 帧停止。

同批 `lm_steps.npz` 的 141 步 CPU 辅助回放如下，分母为 36,096 个 FSQ 潜变量。与此前 127 步记录分开统计。`mat53` 是同一路径中恢复 17 个 MLP 矩阵为 Q8_0 的中间候选。

| 候选 | GGUF MiB | FSQ 格点变化 | 单步最多变化 | mu 平均 cos | mu 最低 cos |
|---|---:|---:|---:|---:|---:|
| lm10 | 1,103.76 | 509 | 21 | 0.99991125 | 0.99972028 |
| mat53 | 1,040.01 | 544 | 25 | 0.99990849 | 0.99963085 |
| mat19 | 1,003.10 | 576 | 26 | 0.99990841 | 0.99964508 |

`mat19` 的格点变化比 `lm10` 多 67 个。两者的闭环停止位置也不同，仍需多文本评测 CER/WER、SIM、DNSMOS 和停止行为。

[Q8_0 尺度对照](q8-scale-results.md)固定 mat19 布局。MSE 和激活感知两组均通过 L0，但未通过 L1 的 `lm_hidden`。保留 AbsMax 编码。
[固定尺度误差补偿实验](q8-rounding-results.md)中，混合 GPTQ 对 77 个投影使用误差反馈，保留原始文件大小。主机和 QCS8550 的 L2、L4 均通过，128 条 K12 留出录音的 FSQ 格点变化比 mat19 少 13.55%。L1 最大误差余量缩小，仍为实验候选。

[AWQ 通道缩放实验](q8-awq-results.md)中，仅缩放 Q/K/V 的留出集格点变化比 mat19 少 4.33%，但三组方案的 L1 均未通过。

[全量 GPTQ 局部误差优化](q8-gptq-refine-results.md)保留全部 149 个 Q8_0 投影的 GPTQ 编码。A12 的 L1 末位误差从 3.19% 降至 1.80%，新增 128 条录音的 FSQ 格点变化减少 6.33%。两端 L2、L4 均通过，原版 A12 保留为回退，语音质量待测。

#### QCS8550 短句性能

Ubuntu ARM64，CPU5～7 performance，3 线程，三个影子开关全关，九列 `all`，行分配 `auto`。固定克隆音色，文本“你好，欢迎体验 VoxCPM 语音合成模型。”，seed 42、10 步、tempo 0.85。两组交错各跑五轮，表中均取 RTF 中位轮。启动前 CPU 热区最高温度为 38.0～65.2 °C，全部通过四种形状的加权边界和 CPU 映射检查。组内五份 WAV 逐字节一致。

| 版本 | 帧数 | Prefill ms | Decode ms | 合计 ms | 变速后时长 s | RTF | 双 LM ms/次 |
|---|---:|---:|---:|---:|---:|---:|---:|
| lm10 | 30 | 1,815 | 9,154 | 10,969 | 5.649932 | 1.941439 | 26.6 |
| mat19 | 32 | 1,385 | 9,632 | 11,017 | 6.023878 | 1.828888 | 19.1 |

`mat19` 的 Prefill 耗时降低 23.7%，双 LM 单步耗时降低 28.2%，RTF 降低 5.8%。该句多生成两帧，整句计算耗时增加 48 ms。以上结果限于本次短句，未验证长句。实验日志、音频与分组清单保存在本机 `assets/out/lm-matrix/19/`。
