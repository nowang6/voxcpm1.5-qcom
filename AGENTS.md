# VoxCPM1.5 高通端侧量化与推理

使用简体中文。先读 [架构与决策](docs/architecture.md)，再读相关子工程的 README。Python 仅用各子工程的 uv 环境，先 `source .venv/bin/activate`，禁用全局 Python。

**当前状态（2026-12-23）** VoxCPM1.5 输出 44.1 kHz，每轮生成 4 个 latent 帧。默认 `q4_0` 未通过 L1、主机 L2 和默认配置 L4。常规部署使用 CFG-QAT P-full + A12（`cfg-qat-P-full-fsq_mat19_gptq149_a12`），仅开启 DiT MLP 重排，已通过主机、QCS8550 与 SM6650 实机验收；SM6650 于 2026-12-23 以部署包 `sm6650-m1/` 完成 M1 验收（三组 L2/L4/开环逐字节、16 条配对、压力与显式回退）和 124 条困难集评分。评测特征和脚本已迁移。详见[验收快照](quantization/README.md#验收快照)与[推理测试](inference/unit-test-plan.md)。

[第二阶段 DiT 量化感知蒸馏](dit-qat-distill/README.md) 的 P-smoke 已退役，仅保留历史实验记录。部署、性能组和回归使用 P-full + A12，性能组开环使用 `assets/mock/references/cfg-qat/P-full/dit.npz`。激活伪量化训练已实现（`--act_mode ggml`）；P/M/A 两路径 PTQ 与六组 2,000 步对照显示激活 STE 在 P、A 上均无增益，仅权重训练的收益迁移到含激活路径，A 训练后仍不及 P。P 完整训练配方定为仅权重 + lr 1e-7 + 固定块尺度 + 按含激活路径选模（`--select_path alt`），A 不投入长训；量化器 M/A/B 支持与端侧验收待做。P 完整训练 `runs/P-full`（28,620 步）已完成并部署验收：DiT 走 P 布局，板端 RTF 比原版 A12 低约三成、模型小 78.71 MiB，默认版本克隆样音试听认可，双板配对与 SM6650 困难集评分见[流式验收](docs/performance-and-acceptance.md#双板流式推理验收)。见 [P-full 部署记录](dit-qat-distill/README.md#09-p-full-完整训练与部署2026-12-22) 与[性能对比](docs/performance-and-acceptance.md#p-full-部署候选2026-12-22)。另见 [W8A8 方案](dit-qat-distill/docs/qat-w8a8-plan.md) §6 与[退化分析](dit-qat-distill/docs/training-P-lr1e-6-degradation.md)。

**QCS8550 性能基线（2026-12-22）** [P-full + A12 九列双内核 + P0 联合优化 AB](docs/performance-and-acceptance.md#p0-性能基线) 的短句和长句五轮 RTF 中位数为 1.129733 和 1.075367。R0（默认部署开关）为 1.329817 和 1.235056，P1-A 为 1.101347 和 1.047340。后续优化与同构建 AB 交错比较，R0 作数值对照。30 份 WAV 逐字节一致。P0 和 Q8 Lane 默认关闭。GCC 11 单行 SDOT 保留乘法舍入（[D15](docs/architecture.md#8-设计决策记录)）。

**SM6650 性能（2026-12-22）** 旧部署 `dit_fsq_lm10`（九列 `off`、P0 关闭）短句和长句三轮 RTF 中位数为 9.839279 和 9.598309；显式 `VOXCPM_DIT_MATMUL9=f16` 后为 2.536036 和 2.302113，叠加 A4 为 2.218247 和 2.132443。七组 L4 通过，27 份 WAV 与 R0 逐字节一致。Android 默认仍为九列 `off`，SM6650 使用时须显式开启。VAE 兼容 SDOT 内核须与 ggml 同用 `vmlaq` 并沿用编译器默认收缩（[D14](docs/architecture.md#8-设计决策记录)），否则 NDK 构建下 B4、AB、P1-A 不逐位。见 [SM6650 复测](docs/performance-and-acceptance.md#sm6650-复测2026-12-22)。

## 两阶段蒸馏与术语

遵循[两阶段蒸馏](docs/distillation.md)和[模型变体](docs/model-variants.md)。明确写出 CFG 教师、CFG 学生、QAT 教师或 QAT 学生。CFG-PTQ 从第一阶段直接量化，CFG-QAT 经过第二阶段。推理中的 `use_distill` 表示 CFG 单分支，两类都启用。

第二阶段在 `dit-qat-distill/` 中运行 `python -m dit_qat.xxx`。冻结第一阶段的 `k12_single_v1/final` 作为教师，学生从同一检查点初始化。不同实验独立保存统一权重、GGUF 与开环参考，共享原始录制。

## 工作流与约束

本机 Linux x86_64 负责开发、导出、量化、QA 和编译，主机构建仅供开发验证。导出、量化、推理三个子工程独立构建、互不链接，只通过 GGUF 和 `assets/mock/` 对接。

- [导出](model-export/README.md) → FP16 GGUF 和分词器。用 `python -m tools.verify` 对拍原仓（阈值 `1e-6`）。原仓在 `~/code/voxcpm1.5-0.5b`，权重在 `/data/models/VoxCPM1.5`（`model.safetensors` 和 `audiovae.pth`）。对拍环境的 torch 版本须与原仓一致。
- [量化](quantization/README.md) → Q4_0 GGUF。必须用 `-DGGML_OPENMP=OFF`，用 `run_qa.sh` 跑 L0/L1。仅以 `prefill.npz` 为主验收依据，禁止按结果倒调门槛，调整须记录校准依据（D9）。
- [推理](inference/README.md) 只用 `tts-bin` 合成。修改推理代码时遵守下方运行时约束。
- [评测](eval/README.md) 用 `eval_all.sh` 计算 CER/WER、SIM、DNSMOS。`eval/scripts/device_eval.sh` 仅适用于 SM6650。
- [第一阶段 CFG 蒸馏](cfg-distill/README.md)面向 VoxCPM1.5：教师 `/data/models/VoxCPM1.5`，学生为 8 层 DiT + `cfg_mlp`（91 张量），条件张量 `x1`/`cond` 为 `(64,4)`，数据在 `/data/datasets/cfg-distill/voxcpm1.5/`，产物在 `/data/models/voxcpm1.5-0.5b-distill/`。训练数据是 K12 教材 TTS 音频 `k12_tts_out`（单一音色、44.1 kHz，转写取 `k12_tts_input.json` 的 `final` 字段），清单由 `scripts/build_k12_manifest.py` 生成。只使用匹配 8 层 DiT 和 4 帧 patch 的学生权重， `/data/datasets/cfg-distill/train*` 的 LMDB 不能复用。训练时保持教师冻结、`cfg_mlp` 零初始化、`distill_use_dt=False`、`t_sampling uniform`、`cfg_lr_mult 10`、推理 `cfg_value` = 训练 `w`（2.0），`num_iters` 按 LMDB 实际 patch 数取 2 epoch。1.5 的首步 loss 基准以 cfg-distill/README 记录为准，偏离基准 ±10% 以上停训检查权重。

- [代码检查](docs/architecture.md#9-代码检查与守卫)：提交前跑 `scripts/lint.sh`（ruff / clang-format / shellcheck / G1～G5 项目守卫）。`git commit` 由 pre-commit 钩子自动触发，只查暂存区；手动全量用 `bash scripts/lint.sh --all`。G1～G5 分别拦截 vendored ggml 改动、两棵 ggml 的 Q4_0/Q8_0 核心漂移、cmake 必带开关缺失、QCS8550 运行配方漂移和 shell 缺 strict 模式。lint 不替代 L0～L4 数值验收。
- [形式化](formal/README.md)：TLA+ 规格与 TLC 检查。先 `bash formal/scripts/fetch_tools.sh`，再 `bash formal/scripts/run_all.sh`。jar 位于 `~/.local/share/tlaplus/`。模型检查不替代 L0～L4 数值验收。

量化和推理的 ggml 分别为 0.9.7 和 0.22.0，禁止互换或单向同步。Q4_0/Q8_0 核心算法须逐字节一致。

## 推理运行时约束

- **内存**由 WeightStore 管权重，模型持久 buffer 存派生张量和 KV，KV 禁入 gallocr arena，图 arena 只存激活。CPU gallocr 一次 reserve 后复用。base/res 共享 arena，禁止在 `tensor_set` 与本图 compute 之间执行其他图。
- **KV** 先清零。seq 用 sink cpy 写槽位 view，step 用 `ggml_set_rows` 按运行时位置写。读取用全长 view 和前缀 mask。GQA 用 `flash_attn_ext`，禁止手动 repeat。
- **CFG 单分支 DiT** 保持 GGUF 精度。VoxCPM1.5 学生有 65 个二维矩阵，44 个保留 F16，仅允许重排第 1～7 层已有的 21 个 Q8_0 SwiGLU 矩阵。影子先用 `off`，启用重排时检查 `q8_copy=21` 且所有转精度计数为 0（QCS8550 已于 2026-12-20 核对），并复验 L4 和 单分支 DiT 开环。**除已验收的 P-full + A12 外，FP16 和保留 F16 分组的候选默认三开关全关。** 必须显式设置 `VOXCPM_PREFILL_QC=off VOXCPM_LM_QC=off`，避免重新量化。DiT 全 F16 时必须设置 `VOXCPM_DIT_QC=off`。仅上游保留 F16、CFG 单分支 DiT 仍为 P 布局的候选（如 QAT `fsq_lm10`）可单独启用 `VOXCPM_DIT_QC=cpu_q4 VOXCPM_DIT_QC_SCOPE=mlp`，须核对 `q8_copy=21`、转精度计数全零并复验同配置 L4 和开环。脚本优先读取主机同源 GGUF。官方版不走 单分支精度保护。
- 静态图在循环外构建，循环内只用 `tensor_set` 换输入，紧接本图的 compute。详见[架构文档 §6](docs/architecture.md#6-推理运行时)。

## 合成、对拍与 RTF

- **本机和端侧合成、测 RTF 均须克隆语音**。从 `inference/` 运行时传 `--prompt-feat ../assets/out/zero_shot_prompt_feat.npz --prompt-text "$(cat ../assets/zero_shot_prompt.txt)"`。在主机[生成参考音色特征](inference/README.md#生成参考音色特征)，部署时同步 NPZ 和转写。
- **录制与复用**：优先复用同源 `assets/mock/`。重录时向原仓显式传入 `seed=20260920`。更换录制后同步更新[单分支 DiT 开环参考](model-export/README.md#cfg-单分支-dit-开环参考)，按同批输入比较，历史帧号只适用于原录制。
- **L2/L4 对拍**用原始 `assets/mock/` 整包，含完整 `captures/`。L2 跑 `voxcpm-prefill-forward`（退出码 0 通过），L4 用 `tts-bin --timesteps 10`，将 `--x0-dir` 指向 `captures/`，其余参数见[对拍示例](inference/README.md#l2-与-l4-对拍)。
- **RTF** 固定 `--timesteps 10 --enable-time-stretch --tempo 0.85`。用 (prefill + decode) 除以变速后音频时长，排除加载、建图和 warmup。取回音频和日志，报告板型、后端、绑核、线程数、prefill、decode、合计及 RTF。
- **`tts-bin` 默认部署 P-full + A12，使用 `VOXCPM_DIT_QC=cpu_q4 VOXCPM_DIT_QC_SCOPE=mlp VOXCPM_PREFILL_QC=off VOXCPM_LM_QC=off`，原版 A12 回退预设 `a12` 三影子全关**。复验基础 `q4_0` CFG 单分支模型在端侧合成和测 RTF 时用 `VOXCPM_DIT_QC=cpu_q4 VOXCPM_DIT_QC_SCOPE=mlp VOXCPM_PREFILL_QC=cpu_q8 VOXCPM_LM_QC=cpu_q4 VOXCPM_LM_QC_SCOPE=mlp`（单分支精度保护下只重排 21 个 Q8_0）。VoxCPM1.5 官方 DiT 在 `cpu_q4 + mlp` 下会把全部 MLP 降为 Q4_0，官方版 DiT 影子用 `off`。x86 主机无 I8MM，影子派生自动跳过。开关和派生日志见[影子权重专题](docs/shadow-weights.md)。
- **影子开关的数值以 L4 为准**。须确认 cond0 校验通过、frame0 mu cos ≥ 0.999 且 stop 正常触发。换板型或重新构建后，先用同一影子配置跑 L4；未通过的配置，其音频和 RTF 均无效。
- **九列内核行分配**由 `VOXCPM_DIT_ROW_SPLIT` 控制。VoxCPM1.5 CFG 单分支用 `VOXCPM_DIT_MATMUL9` 选择九列内核，识别为 QCS_KALAMAP 的 Linux QCS8550 默认 `all`，其他平台默认 `off`。官方双分支使用 ggml。行分配模式在 Linux 上默认 `auto`，Android 默认 `off`。九列内核未启用时不改变线程池。换板或比较 RTF 前，按实际模式核对收尾的 `[dit-split]` 日志。加权结果须为 `auto`、`pin_requested=1`，各形状均定稿并给出 `bounds` 和测量窗实测的 `cpu=` 映射。自动绑核要求 2～8 线程且可用 CPU 数等于线程数。回退或测量未完成时须单列。`even` 核对绑核请求与均分，`off` 核对均分，两者均无需边界和测量窗。Android 的默认线程池独立于行分配。见[推理说明](inference/README.md#dit-九列矩阵乘法)。

## 端侧运行

两端当前仅用 CPU，`tts-bin` 显式传 `--backend cpu --threads 3`。交叉编译确保 `GGML_CPU_ARM_ARCH=armv8.6-a+dotprod+i8mm`（CMake 默认注入）。

- **SM6650**（Android 16）用 NDK r27d 和 ADB [部署](inference/README.md#sm6650-部署与合成)到 `/data/local/tmp/voxcpm-mp/`，用 `OMP_NUM_THREADS=3 taskset e0` 绑定 CPU5～7。测性能时用 performance 锁频，多轮取中位数，结束后恢复 walt。测 RTF 记录温度，约 45 °C 以上会降频。九列内核和 P0 开关在 `adb shell` 命令前以环境变量显式传入，`VOXCPM_DIT_MATMUL9=f16` 已于 2026-12-22 按 §6.7 验收。
- **QCS8550**（Ubuntu 22.04 aarch64，`ssh qu`）推理、对拍、性能测试一律用 `OMP_NUM_THREADS=3 taskset -c 5-7` 启动。使用在役影子配置前须同步更新后的 `libggml-cpu.so.0` 及其链接目标，按 [L4 示例](inference/README.md#qcs8550-l4-对拍) 复验。
