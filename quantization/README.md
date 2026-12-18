# quantization —— VoxCPM 统一 GGUF 离线量化与质量保障

从同源 FP16 GGUF 生成混合精度 GGUF，按[量化验收标准](../docs/quantization-qa.md)验证文件和模型精度。以下命令在 `quantization/` 目录执行，默认使用 [VoxCPM1.5 官方版](../README.md#1-导出模型和分词器)。

> 代码仍按 VoxCPM-0.5B 实现，VoxCPM1.5 的产物尚未生成。下表的类型分布、验收快照和门槛均为 VoxCPM-0.5B 的记录，VoxCPM1.5 适配后须重新验收，见[迁移说明](../docs/migration-voxcpm1.5.md#32-quantization)。

| 版本 | GGUF 张量数 | Q4_0 / Q8_0 / F16 | FP16 → 量化后大小 |
|---|---:|---:|---:|
| VoxCPM1.5 官方版（目标） | 579 | 待验收 | 约 1611 MiB（张量数据） → 待验收 |
| VoxCPM-0.5B 蒸馏版（旧在役） | 472 | 13 / 258 / 201 | 1299.46 → 715.74 MiB |
| VoxCPM-0.5B 官方版 | 468 | 13 / 258 / 197 | 1295.46 → 711.73 MiB |


## 目录结构

```text
├── quantize.cpp              # 离线量化 CLI：GGUF 读取 → 逐张量类型决策 → 多线程
│                             #   ggml_quantize_chunk → 写出（含类型/尺寸统计报告）
├── include/voxcpm/common.h   # 公共宏 / Error / GGUF+ggml 智能指针
├── third_party/ggml/         # vendored ggml（量化算法实现，纯 CPU 流程）
├── validate_block_level.py   # L0：全文件反量化 vs fp16，格式理论上界 + 结构断言
├── validate_prefill_q4_0.py  # L1 主验收轨：真实录制输入双轨（硬断言 + 压力轨）
├── validate_base_lm_q4_0.py  # L1 辅：Base LM 单步（T_past×链式 2 步 vs 原仓 fp32）
├── validate_residual_lm_q4_0.py # L1 辅：Residual LM 单步（residual_hidden/mu/KV）
├── validate_feat_encoder_q4_0.py# L1 辅：Feat Encoder mock×10 + 真实录制开环
└── run_qa.sh                 # QA 链一键回归（fp16 自对照 → L0 → L1 主验收 → 单步辅验）
```

## 构建

依赖：CMake ≥ 3.14，支持 C/C++17 的编译器（量化为纯 CPU 流程，无需 GPU backend）。

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_OPENMP=OFF
cmake --build build --target quantize -j$(nproc)   # 产物 build/quantize
```

> `GGML_OPENMP=OFF` 必须显式给出：本机的 CMake OpenMP 探测会找到
> `/usr/lib/llvm-10/lib/libomp.so`（链接期可用），但该目录不在 loader 默认
> 搜索路径，运行期报 `libomp.so: cannot open shared object file`。quantize 的
> 并行走 `std::thread`（`--threads`），不依赖 ggml 的 OpenMP 路径，关掉无影响。

## 量化

```bash
# F16 → 在役 q4_0 策略产物
./build/quantize \
    --input ../models/voxcpm1.5-0.5b-unified-fp16.gguf \
    --output ../models/voxcpm1.5-0.5b-unified-q4_0.gguf \
    --threads 8

./build/quantize --input ... --type q8_0 --output ...   # Q8_0 基础策略，仍保留 DiT 精度规则
./build/quantize --input ... --type q4_0 --dry-run      # 只出统计不写文件
```

| 参数 | 说明 | 默认 |
|---|---|---|
| `--type {q4_0\|q8_0\|q4k_mlp\|q5k_mlp\|q6k_mlp}` | 基础类型；`q?k_mlp` 为实验模式（见决策记录，未采用） | `q4_0` |
| `--mlp-q8-layers 7,23` | q?k_mlp 模式下的 MLP 层保护（实验复现用） | 空 |
| `--embed-q4-k` | 实验：`embed_tokens → Q4_K`（实测未过主验收轨，仅留复现能力） | 关 |
| `--imatrix PATH` | 激活加权量化（仅 K 量化消费；项目已决定不采用） | 空 |
| `--threads INT` / `--dry-run` | 并行线程 / 只统计 | 4 / 关 |

## 在役量化策略（`quantize.cpp` `choose_target_type`，优先级从高到低）

| 匹配 | 类型 |
|---|---|
| AudioVAE 专属：`.bias`/`.alpha`/`fc_logvar`/`sr_cond` embedding/depthwise(7×1×C) | F16 |
| 通用保留组：`stop*`、1D、`.bias`/`.alpha`、`*_norm.weight`、`special_token` | 原样透传 |
| `dit.*` 2D：layer0 以外的 SwiGLU MLP → Q8_0；其余（attn、layer0 MLP、proj、time_mlp）→ F16（layer0 cond token 激活离群值 max≈200 + 10 步 ODE 放大，量化实测否决）。VoxCPM-0.5B 命中第 1～3 层 9 个矩阵，VoxCPM1.5 为第 1～7 层 21 个 | 见左 |
| `embed_tokens` / `base_lm.*` / `residual_lm.*` / `feat_encoder.*` / `fsq_layer.*` / 各 `*_proj` / `enc_to_lm_proj` | **Q8_0** |
| AudioVAE 转置卷积（`decoder.model.{N}.block.1.weight`，3D 折叠 2D `[K*Cout, Cin]`） | Q8_0 |
| AudioVAE 普通卷积核（3D 折叠 2D，行宽整除 32；折叠失败降级 F16） | Q4_0 |

**3D 折叠**：ggml 按行（ne[0]）分块量化，3D 卷积核直接量化会导致行宽（=K，3/7/16）
不整除块大小。折叠是纯 reshape，反量化后扁平元素序与原 F16 完全一致；折叠后行宽
不整除 32 的走形状兜底（regular conv 降级 F16，其余原样保留并计入 `skipped_for_shape`）。

表中类型只描述磁盘文件。设备的[影子权重](../docs/shadow-weights.md)在加载后派生，不计入文件大小或 L0 类型统计。例如，双 LM 的 MLP 在 GGUF 中为 Q8_0，单步解码时才转为 Q4_0。VoxCPM-0.5B 蒸馏 DiT 默认只重排已有的 9 个 Q8_0 矩阵；VoxCPM1.5 官方 DiT 的影子默认值待定。

DiT 的层保护依据来自 VoxCPM-0.5B 的激活离群值测量。VoxCPM1.5 的 DiT 为 8 层，同一规则会覆盖 21 个矩阵，AudioVAE 解码器也改为 5 级上采样。适配后先用候选产物跑完整 QA 链，再决定是否沿用该规则，不按结果倒调门槛。

被拒方案（q?k_mlp 全档、embed Q4_K、imatrix）按 QA 文档「不删路径」原则保留复现
能力，完整决策记录见 `../docs/quantization-qa.md` §8。

## 质量保障（QA 链）

```bash
cd ../model-export && source .venv/bin/activate && cd ../quantization
./run_qa.sh                 # 默认验收 VoxCPM1.5 官方产物
# 仅诊断候选时使用 ./run_qa.sh 路径/候选-q4_0.gguf --report-only
```

单步辅验后，脚本只从 `../inference/build-host/examples/` 查找 `voxcpm-prefill-forward`，未构建时跳过主机 L2，不回退到旧的 `build/`。可显式设置 `PREFILL_BIN` 指定其他可执行文件（相对路径以调用目录为准，无效则报错）。`--report-only` 只传给 L0 和 L1 主脚本，结构检查和 L2 仍可能失败。主机 QA 不验证 ARM 影子派生，部署前按[设备复验流程](../docs/quantization-qa.md#3-设备复验与测速)检查日志并跑同配置 L4。

| 脚本 | 层 | 口径 |
|---|---|---|
| `validate_block_level.py` | L0 | 全文件逐张量反量化 vs fp16：Q8_0 ≤ amax·(1/254+2⁻¹¹)、Q4_0 ≤ amax·(1/8+2⁻¹¹) 理论上界（含 fp16 scale 舍入项）+ F16 保留组逐字节一致 + 类型直方图结构断言 |
| `validate_prefill_q4_0.py` | L1 | **主验收轨（验收结论唯一来源）**：真实录制输入 `../assets/mock/prefill.npz`（VoxCPM-0.5B 录制为 T=130，VoxCPM1.5 重录后以新 manifest 为准），8 个中间量 + 2 组 KV + 5 项首步衔接硬断言，相对判据（rel × 参考幅值 + 10% 灾难护栏，见 QA 文档 §6.1）；压力轨（mock randn 分布外，信息级 + 结构断言）；`--gguf fp16.gguf` 自对照应全零 |
| `validate_base_lm_q4_0.py` | L1 辅 | Base LM 单步（T_past ∈ {0,10,50,100} × 链式 2 步 vs 原仓 fp32） |
| `validate_residual_lm_q4_0.py` | L1 辅 | Residual LM 单步（同协议，residual_hidden/mu/KV） |
| `validate_feat_encoder_q4_0.py` | L1 辅 | Feat Encoder mock ×10 + 真实录制开环（`lm_steps.npz`） |

新量化方案的决策流程（QA §6.5/§8）：`--report-only` 看全门槛画像 → 硬断言验收 →
采纳/回退并记录，门槛不按结果反向凑。

## 验收快照

以下两节是 VoxCPM-0.5B 的验收记录，保留作门槛校准依据。VoxCPM1.5 适配后在本节新增快照，不覆盖旧记录。

### VoxCPM-0.5B 蒸馏产物（2026-12-10，旧在役，L0–L2 + 主机 L4 通过；钉定夹具 FIXTURE_SEED=20260920）

产物 `../models/voxcpm1-0.5b-distill-unified-q4_0.gguf`（472 张量 = 官方 468 + `dit.cfg_mlp.*` 4；
**13 Q4_0 + 258 Q8_0 + 201 F16**，1299.46 → 715.74 MiB），fp16 基准为同日导出的
`voxcpm1-0.5b-distill-unified-fp16.gguf`。与下方官方产物逐张量比对：VAE / base_lm / residual_lm /
feat_encoder / fsq / proj / stop 共 417 张量**逐位一致**，蒸馏只改 `dit.*`（42 张量改值 + 4 张量新增）。
L0 检查全文件，L1 主验收和 L2 覆盖 prefill 与首步衔接。改动 DiT 后，除设备 L4 外还须做[同源开环回放](../docs/quantization-qa.md#67-蒸馏-dit-专项验收)。

| 环节 | 实测 |
|---|---|
| 量化溯源 | 当前分支源码重建 `quantize`，从在役 fp16 重量化 → 与在役 q4_0 逐字节一致（md5 `aa854a4b94bbb59e9fcf9ce8beb80eda`） |
| fp16 自对照哨兵 | 主验收轨全零 ✔（max\|Δ\|=0、r=1.00000，FSQ 翻转 0/1024） |
| L0 块级 | Q4_0 最差 rel 6.22%（界 12.67%）；Q8_0 最差 4.083e-3（界 4.470e-3）；201 保留组逐字节一致 |
| L1 主验收轨 | enc_raw 2.048（幅值 195，相对 1.05%）、lm_hidden 2.149e-2 / r=0.99939（rel 门槛 1.91e-2，占用 72%）、base/res_kv 0.0908/0.124、缝合 5 项全过、FSQ 翻转 0/1024；embed_tokens max\|Δ\|=9.61e-4、主幅值行 cos min=0.999936 |
| ③ Base LM 单步 | fsq max\|Δ\|=3.46e-2（< 1/3 FSQ 网格 1/9）、raw r=0.99983 |
| ④ Residual LM 单步 | mu max\|Δ\|=2.16e-2 / r=0.99998 |
| ⑤ Feat Encoder | mock curr_embed 4.69e-3 / r=0.99995；真实开环步数以 `lm_steps.npz` 为准，见[当前夹具实测](../docs/quantization-qa.md#62-l1-单步辅助诊断) |
| L2 C++ 对拍 | 9 中间量 + 双 KV + 缝合全过（base_kv 0.393/0.52、res_kv 0.186/0.30、residual_outputs 0.654/1.0、seam residual_hidden 0.105/0.21；fsq 翻转 4/133120），[Summary] PASS |
| L4 主机 Guard（2026-12-18 复验） | `inference/scripts/guard_l4.sh`（x86 三线程，无 I8MM，使用原始 `assets/mock/captures/`，10 步）：cond0 通过，首帧 mu / latent cos 为 0.999314 / 0.999465，182 帧正常停止（索引 181），GUARD PASS |
| L4 设备 | SM6650 本次未执行。QCS8550 的独立复测见[量化 QA](../docs/quantization-qa.md) |

> 原始录制覆盖索引 0～182，主机在录制范围内停止。闭环帧数可随实现和影子配置变化，验收检查 cond0、首帧 mu 和正常停止，Guard 另要求至少 100 帧。

### VoxCPM-0.5B 官方产物（2026-09-20，全链通过；钉定夹具 FIXTURE_SEED=20260920）

| 环节 | 实测 |
|---|---|
| fp16 自对照哨兵 | 全零 ✔ |
| L0 块级 | Q4_0 最差 rel 6.2%（界 12.7%）；Q8_0 最差 4.08e-3（界 4.47e-3）；197 保留组逐字节一致 |
| L1 主验收轨 | enc_raw 2.05（幅值 195，相对 1.1%）、lm_hidden 2.149e-2 / r=0.99939（门槛 3.0e-2，占用 72%，2026-09-20 重校准见 QA 文档 §6.1）、base/res_kv 0.091/0.124、缝合 5 项全过、FSQ 翻转 0/1024 |
| ③ Base LM 单步 | fsq max\|Δ\|=3.46e-2（< 1/3 FSQ 网格 1/9）、raw r=0.99983 |
| ④ Residual LM 单步 | mu max\|Δ\|=2.16e-2 / r=0.99998 |
| ⑤ Feat Encoder | mock curr_embed 4.69e-3 / r=0.99995；真实开环步数以 `lm_steps.npz` 为准 |
| L2 C++ 对拍 | 9 中间量 + 双 KV + 缝合全过（base_kv 0.393/0.52、seam residual_hidden 0.157/0.21，2026-09-20 重校准见 QA 文档 §6.6），[Summary] PASS |
