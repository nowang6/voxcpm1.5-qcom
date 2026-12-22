# VoxCPM1.5 第二阶段 · DiT 量化感知蒸馏

本阶段冻结[第一阶段 CFG 学生](../cfg-distill/README.md)作为教师，训练同结构的伪量化学生匹配教师速度场。PTQ 回放提供同布局的免训练对照。见[两阶段蒸馏](../docs/distillation.md)、[模型命名](../docs/model-variants.md)和[实验检查点导出](../model-export/README.md#实验检查点)。

[下一轮 W8A8 训练与验收方案](docs/qat-w8a8-plan.md)涵盖 P 布局激活模拟补测、A 布局 56 个矩阵的训练对照及板端验收；训练侧能力与六组短程对照已完成（§0.8，方案 §6）。

**状态（2026-12-22）：子工程已实现并冒烟验证；QAT 产物的导出 → 量化 → 主机/QCS8550 L2/L4/开环/RTF 链路已用 40 步冒烟检查点打通（§0.6）。首轮完整训练 `runs/P`（lr=1e-6）在单步阶段退化，于 step 14312 被误设的越界判据终止，best 仍为 PTQ。训练保护已按 [退化分析](docs/training-P-lr1e-6-degradation.md) §5 修复（§0.7），帧 13 已定位到 ggml 动态激活量化（分析 §7.4），四组短程对照结果见分析 §7.5。激活伪量化训练（`--act_mode ggml`）与 P/M/A 两路径 PTQ、六组 2,000 步对照已完成（§0.8）：激活 STE 无增益，仅权重训练的收益迁移到含激活路径；A 训练后仍不及 P。**P 布局完整训练 `runs/P-full`（仅权重 + lr 1e-7 + 固定块尺度 + `--select_path alt`，28,620 步）已完成，产物已导出、量化并通过主机与 QCS8550 的 L0/L1/L2/L4、单分支 DiT 开环与 RTF（§0.9）；语音质量未测。** 参考同机 `voxcpm-qnn/dit-qat` 的分阶段实验，目标是在 QCS8550 和 SM6650 三核 CPU 上降低克隆合成 RTF，保持 K12 教材朗读准确性、音色、音质和停止行为。首轮固定已通过主机和 QCS8550 L4 的 `dit_fsq_lm10` 的非 DiT 权重，先测无需训练的离线量化（PTQ）。有可重复的速度收益且质量不足时，才对同一布局做量化感知训练（QAT）。§1～§5 为设计正文，§0 记录实现、用法与首轮结果；两者冲突处以 §0 为准并在 §0 说明原因。

## 0. 实现、用法与首轮 PTQ 结果

### 0.1 环境

```bash
cd dit-qat-distill && uv sync && source .venv/bin/activate     # Python 3.12，torch 2.15.0，gguf 0.19.0
```

本工程不装为包，CLI 一律从 `dit-qat-distill/` 目录以 `python -m dit_qat.xxx` 运行。模型定义不 vendoring：`env.locdit_module()` 用合成包按文件加载 cfg-distill 的 `local_dit.py` 与 `minicpm4/{config,cache,model}.py`（镜像 `model-export/tools/common.py:103-211`），绕过 `voxcpm/__init__.py`（→ transformers）和 `locdit/__init__.py`（→ `torch.func`）。LMDB 读取移植自 `cfg-distill/scripts/train_voxcpm_distill.py:41-194`。

```
dit-qat-distill/
├── pyproject.toml / .python-version / .gitignore
├── dit_qat/
│   ├── env.py        路径常量、合成包加载、精度设置（TF32 关、matmul 最高精度、SDPA 固定 MATH 后端）
│   ├── model.py      build_locdit / build_tiny_locdit、load_checkpoint（strict 91 键，默认路径强制 SHA）、frozen_bytes_hash
│   ├── fakequant.py  Q8_0 / Q4_0 / F16 伪量化（与 ggml _ref 字节一致）、to_bytes、STE、forward_value_check、q8_0_act_round、激活伪量化 fake_quant_act(_ste)
│   ├── ggml_ref.py   ctypes 封装两份 libggml-base.so（0.9.7 / 0.22.0），load_both() 以 ggml_version() 自检
│   ├── parity.py     单张量字节对拍：本实现 vs gguf.quants vs 两份 ggml vs 现有 GGUF 文件
│   ├── layouts.py    布局 F/P/M/A/B/C 规则表与计数
│   ├── apply.py      FakeQuantLinear（类替换 + _version 缓存 + act_mode 激活伪量化）、apply_layout / clear_layout / act_mode_override
│   ├── solver.py     make_t_span / rollout / rollout_window（镜像 verify_distill.py:76-97）
│   ├── data.py       LMDB 读取 + Batch + epoch_indices / make_loader(start_batch) / load_batches
│   ├── losses.py     E(e)、Lv、Ltraj、窗口集合、t 网格与分桶诊断
│   ├── metrics.py    开发集逐步指标（cos / rel_l2 / max_abs，p1 选模键）、求解点速度误差 vel_on_traj；evaluate_terminal 只做轨迹
│   ├── scalefix.py   F1 固定块尺度约束（capture / project / scale_change_rate）
│   ├── encode_stats.py  §3.5 编码与尺度变化五项比例
│   ├── ptq_replay.py CLI：固定输入 PTQ 回放（--act_mode）、第零步 Lv 基线、字节对拍、--dev_eval 全开发集两路径评估
│   ├── calib.py      CLI：各窗口 Ltraj 分布与上限、Lv / Ltraj 梯度范数（--act_mode）
│   ├── step_dump.py  CLI：逐步轨迹转储（FP32 / 伪量化 / 模拟 ggml 激活处理），配合 VOXCPM_DIT_STEP_DUMP 归因
│   ├── report.py     CLI：多个训练目录的开发集对照表（p1 / alt p1 / mean / min / rel_l2 / 第 6～10 步 / Lv@0.7 / 求解点误差 / 编码五项）
│   ├── train.py      CLI：QAT 训练 / 续训 / 预检 / 评估 / 保存，含训练保护与 --act_mode
│   └── export.py     91 键 FP32 裸名 model.safetensors + manifest，可选 GGUF 字节对拍
└── tests/            conftest.py、tiny_workspace.py（tiny 模型 + tiny LMDB）与各模块测试（以 pytest --collect-only 为准）
```

### 0.2 用法

```bash
pytest -q -m "not slow"      # 单元 + ggml/gguf 字节对拍 + tiny 训练/续训冒烟，约 1 分钟
pytest -q                    # + slow：真实检查点逐帧复现全部 latent_ref、65 张量 × 2 类型字节对拍
ruff check .                 # 根 ruff.toml，行宽 120

# PTQ 回放（CPU 与参考位级可比；F 用 fp16.gguf，P 用默认 q4_0.gguf，二者 DiT 布局分别就是 F 与 P）
python -m dit_qat.ptq_replay --layout F --out runs/ptq/F --gguf ../models/voxcpm1.5-0.5b-cfg-k12_single_v1-fp16.gguf
python -m dit_qat.ptq_replay --layout P --out runs/ptq/P --gguf ../models/voxcpm1.5-0.5b-cfg-k12_single_v1-q4_0.gguf
python -m dit_qat.ptq_replay --layout A --out runs/ptq/A          # M/A/B/C 无 GGUF 可对拍，只对 ggml / gguf.quants

# QAT（完整：--num_iters auto = floor(2·3,663,405/256) = 28,620，前半单步后半联合，每 500 步评估）
# calib 默认开启梯度检查点，可用 --no-grad_ckpt 关闭
# 先校准各窗口 Ltraj 上限（与第零步基线同数据），训练时用 --ltraj_bounds 指定；缺省则在 step 0 现算并记录
python -m dit_qat.calib --layout P --out runs/ptq/P/ltraj_bounds.json
python -m dit_qat.train --layout P --save_path runs/P --step0_baseline runs/ptq/P/step0_lv.json \
    --ltraj_bounds runs/ptq/P/ltraj_bounds.json
python -m dit_qat.train --layout P --save_path runs/P --step0_baseline runs/ptq/P/step0_lv.json --resume auto   # 续训，幂等
# 冒烟（GPU 约 1.5 分钟）：40 步 = 20 单步 + 20 轨迹，两次评估各 2 批
python -m dit_qat.train --layout P --save_path runs/smoke/P --device cuda --max_steps 40 --traj_start 20 \
    --val_every 10 --val_batches 2 --step0_baseline runs/ptq/P/step0_lv.json
# F1：固定每个 32 元素块的尺度（冻结初始极值元素，Q4_0 还须避免更早的异号元素在 F16 舍入后并列）
python -m dit_qat.train --layout P --save_path runs/F1 --lr 1e-7 --fix_block_scale --stop_after 2000 --num_iters auto --val_every 200

# 激活伪量化（docs/qat-w8a8-plan.md §3.2）：--act_mode ggml 在量化权重矩阵乘入口做动态 Q8_0、F16 权重入口做 F16 舍入，
# STE 对输入恒等；训练 / 第零步基线 / 开发集评估 / Ltraj 校准须用同一模式，validate 另算另一条路径存入 alt。
# 每个布局 × 激活模式各自 ptq_replay 生成基线（ggml → runs/ptq/<layout>-act），--dev_eval 另给两路径的全开发集评估。
python -m dit_qat.ptq_replay --layout A --act_mode ggml --dev_eval --device cuda
python -m dit_qat.train --layout A --act_mode ggml --save_path runs/A-QAT-1 --lr 1e-7 \
    --step0_baseline runs/ptq/A-act/step0_lv.json --num_iters auto --phase1_frac 1.0 --lambda_traj 0 --stop_after 2000 --val_every 200
python -m dit_qat.calib --layout A --act_mode ggml --out runs/ptq/A-act/ltraj_bounds.json   # 进轨迹阶段时才需要
# 仅权重训练 + 按含激活路径选模（§0.8 结论）：训练路径 none，best/ 取 alt（ggml）的终点 p1
# --snapshot_steps 另存中间快照 step_XXXXXXX/（须为 --val_every 的倍数且小于总步数），供比较训练时长的影响
python -m dit_qat.train --layout P --save_path runs/P-full --lr 1e-7 --fix_block_scale --select_path alt \
    --step0_baseline runs/ptq/P/step0_lv.json --num_iters auto --phase1_frac 1.0 --lambda_traj 0 --val_every 500 \
    --snapshot_steps 2000,5000,10000

# 导出核对：step_0000000 与检查点等价，应与同布局 GGUF 逐字节一致；final 只记录（训练后自然不同）
python -m dit_qat.export --ckpt runs/smoke/P/step_0000000/model.safetensors --layout P \
    --gguf ../models/voxcpm1.5-0.5b-cfg-k12_single_v1-q4_0.gguf --require_parity

# 逐步归因：ggml 侧 VOXCPM_DIT_STEP_DUMP=<path> inference/build-host/examples/voxcpm-dit-replay <GGUF> <npz>，
# PyTorch 侧输出 FP32 / 伪量化 / 模拟 ggml 激活处理的逐步轨迹
python -m dit_qat.step_dump --layout P --emulate_act --out ../assets/qat/frame13/pytorch-steps.npz

# 多组对照表（开发集评估史，以首个目录的 step 0 为配对基线）
python -m dit_qat.report runs/B1 runs/B2 runs/C1 runs/F1
```

`ptq_replay` 产物（`--out`，默认 `runs/ptq/<layout>`，`--act_mode ggml` 为 `runs/ptq/<layout>-act`）：`openloop.csv`（每帧每步 cos / rel_l2 / max_abs，vs 本进程教师与 vs `latent_ref`）、`summary.json`（恒等检查、`act_mode`、终点 cos mean/p1/min、worst_idx、index_13、逐步 vs 教师、首个低于 0.9999/0.999/0.99 的步）、`step0_lv.json`（固定 dev 批次与种子的第零步 Lv，含批次内容摘要与 `act_mode`，train.py 两者都核对）、`byte_parity.json`、`latents.npz`（师生 11 步轨迹）、`dev_eval.json`（`--dev_eval`：`none` / `ggml` 两条激活路径的全开发集 `DevEvaluator` 全指标，z 种子与 `train --seed 42` 一致）。退出码 1 表示恒等失败、非有限值或同类型字节不一致。

`train` 产物（`--save_path`）：`manifest.json`（提交、args、`act_mode`、逐张量 {target, trainable, shape}、冻结哈希、数据指纹、`n_optimizer_params`、`guard`、`fix_block_scale`）、`train.log`（JSONL，含窗口、裁剪、ips）、`latest.pt`（模型 / 优化器 / 调度器 / 步 / epoch / 批位置 / num_iters / `act_mode` / 可训练集合 / 冻结哈希 / 最佳 / 评估历史 / 保护基准与越界计数 / RNG）、`ltraj_bounds.json`（现算时，含 `act_mode`）、`block_scale.pt`（F1）、`step_0000000/`、`best/`（按训练激活路径的终点 cos p1 选模）与 `final/`（各含 `val.json`）、`--snapshot_steps` 指定的 `step_XXXXXXX/`（中间快照，含 `val.json`）、`val_history.json`（含 `act_mode`、`alt`（另一条激活路径的 terminal / per_step）、`encode_change`、`vel_on_traj`、`block_scale`）、`diverged/`。退出码 0 成功、3 非有限值 / Lv 越界 / 同窗口 Ltraj 连续越界、4 预检失败（含 `--act_mode` 与 latest.pt、step0 基线或 Ltraj 校准不一致）。

### 0.3 与设计正文的差异及依据

| 项 | 正文 | 实现 | 依据 |
|---|---|---|---|
| STE | §4 `W + stop_gradient(dequant(quant(fp16(W))) − W)` | `torch.autograd.Function`：前向返回反量化值（逐位），反向恒等 | 正文公式的前向值经两次舍入可差 1 ulp，不满足同节"前向实际值须与反量化值核对"；梯度语义相同 |
| 伪量化频率 | 每次前向 | 按 `weight._version` 缓存，每次优化器更新只算一次 | 实测 65 个二维矩阵 Q8 伪量化 86 ms，单步 fwd+bwd 156 ms |
| 轨迹窗口 | §3 连续 2、4 步窗口 + 完整 10 步 | 集合 `{2@0, 2@4, 2@8, 4@0, 4@6, 10@0}`，默认每次更新均匀抽 1 个（`--traj_mode all` 可全跑） | 全跑 24 次带梯度前向 ≈ 5 s/步（14,310 步 ≈ 20 h）；抽样期望 4 次 ≈ 1.7 s/步（≈ 7 h） |
| 梯度检查点 | §3 "显存不足时先用" | 轨迹阶段默认强制 per-forward checkpoint | 实测 B=256 FP32：单步 0.156 s / 2.30 GiB；无 ckpt 8 步 14.51 GiB（10 步必 OOM）；10 步 ckpt 2.18 s / 2.79 GiB |
| 一维张量 | §2 始终 F16 | 原地 F16 舍入到 `param.data` 并冻结（`clear_layout` 还原） | 26 个一维永不训练；BF16 值在 F16 正规范围内舍入为恒等，仅 4 个偏置里 12 个 \|x\| < 7.4e-6 的元素落入 F16 次正规区、相差 ≤ 3e-8（GGUF 本就存 F16，产物不受影响，见 §0.6） |
| 冻结的二维 F16 组 | — | 主权重保持 FP32，前向走缓存的 F16 值，与 Q8/Q4 目标同一替换 forward | 导出 FP32 后下游 F16 舍入 = 前向值（`export --gguf --require_parity` 已验证） |
| 调度器续训 | — | 只 `load_state_dict`，不 replay | torch 2.15 实测 `LambdaLR.load_state_dict` 后直接 `step()` 与连续 step 逐位一致；cfg-distill 的 replay 是弥补"先 load 再 replay" |
| 伪量化语义 | §4 建模参考实现 | 只建模离线 `_ref`（`quantize.cpp` 的 `ggml_quantize_chunk` 无 imatrix 时直调） | 端侧 `inference/src/dit-requantize.cpp:84` 用 `nearbyintf`（半偶）、`:147` 零块写 +0.0，与参考不同；`tests/test_fakequant.py::V15` 固定差异 |
| 训练保护 | §3 "偏离 ±10% 停训核查" | 更新前检查：Lv 上限只查 Lv；各窗口 Ltraj 上限由 `calib` 校准、同窗口连续越界 N 次才停；非有限值立即停 | 首轮用联合损失对单步上限，轨迹阶段第 2 步误停（[分析 §4.1](docs/training-P-lr1e-6-degradation.md)） |

另一个实测发现：`gguf.quants`（0.19.0）在**全 −0.0 块**上偏离 C 参考——参考的 `max` 初始化为 +0.0 且仅在严格大于时更新，全零块无论零的符号都得 `d = −0.0`（F16 `0x8000`）；`gguf.numpy` 直接取元素值得 `+0.0`。本实现以 C 参考为准（V2 固定）。两份 vendored ggml 的 `_ref` 源码逐行相同，ctypes 对拍全部一致。

### 0.4 首轮 PTQ 回放（2026-12-20，CPU，128 帧，B=1）

| 布局 | 恒等 max\|Δ\| | 字节对拍 | 终点 cos vs 教师 mean / p1 / min | 最差帧 | 索引 13 | 第零步 Lv（8×256） |
|---|---|---|---|---|---|---|
| F | 0 | 91/91（vs `fp16.gguf`、两份 ggml、gguf） | 1.000000 / 1.000000 / 1.000000 | — | 1.000000 | 5e−13 |
| P | 0 | 91/91（vs `q4_0.gguf`、两份 ggml、gguf） | 0.999677 / 0.999179 / **0.965733** | **67** | 0.999816 | 8.24e−5 |

F 对 BF16 检查点是恒等（bf16 ⊂ fp16），回放 ≈ FP32 参考，作流水线自检。P 的逐步 cos_min：第 1～5 步 ≈ 1.0，第 6 步 0.9998，第 7 步 0.9991，第 8 步 0.9937，第 9 步 0.9791，第 10 步 0.9657——误差集中在轨迹后半段（t 小），与 §2 "尾部误差突出"一致，是轨迹损失要针对的对象。索引 13 在 PyTorch 回放中并不特殊（cos 0.9998）；§0.6 的端侧回放进一步表明该帧的偏差需要同时有 Q8_0 权重和 ggml F16 执行路径才会出现，两者单独都不复现，属 inference 侧问题，QAT 不解决该来源。开发集（GPU，前 2×256 个 patch，随机 z）P 布局终点 cos p1 0.9736、mean 0.9990、min 0.8411 @339，尾部比 mock 回放更重。按 D9，以上只记录不设门槛，门槛待多语句、多音色独立校准集确定。

GPU 冒烟（RTX 5060 Ti 16 GB）：预检恒等 0、前向值核对通过、第零步 Lv 对 CPU 基线相对偏差 0.23%；单步阶段约 4.5 it/s，轨迹阶段约 0.6 it/s（B=256，checkpoint 开）；40 步 1.4 分钟。训练后 `final` 与 `q4_0.gguf` 对拍恰好只有 21 个可训练矩阵不同、其余 70 个逐字节不变。

### 0.5 待办

- **P 布局完整训练已完成**（§0.9）：配方为仅权重训练、lr 1e-7、`--fix_block_scale`、单步目标、`--select_path alt` 按含激活路径选模（§0.8；B1、F1、P-W 三次 2,000 步一致）。激活伪量化 STE 在 P、A 上都无增益，不进配方。剩余含激活误差是动态 Q8_0 激活量化本身的底噪，须在推理侧减少量化点才能进一步压低。
- **A 布局不投入长训**（§0.8）：训练后仍不及未训练的 P。候选转向 M（PTQ 退化温和）或 §2 预留的 Q/K 保留 F16 保护布局，后者需先在 `config/dit_layouts.json` 增加规则并做两路径 PTQ。
- 落地 M / A / 保护布局的 GGUF 需 quantization 新增 `--dit-layout` 显式策略（§5），端侧同型重排范围另行评审；ARM 内核舍入实测核对未做。
- P-full 已按 §0.6 链路导出、量化并通过两端 L2/L4、开环与 RTF（§0.9）；语音质量（多文本 CER/WER、SIM、DNSMOS）与多音色泛化仍未测。

### 0.6 导出与推理链路（P-smoke，2026-12-20）

本节仅保留历史实验数据。当前推理、性能测试和回归使用 [P-full + A12](#09-p-full-完整训练与部署2026-12-22)。

用 40 步冒烟检查点 `runs/smoke/P/final`（sha256 `a91208b4…`，仅 21 个 Q8_0 矩阵与 PTQ 不同，其余 70 个张量逐字节不变）打通全链路。**冒烟只验证链路，其数值接近 PTQ，不代表 QAT 质量。** 统一权重目录 `assets/weights/cfg-qat/P-smoke/`（不入库），GGUF 在 `models/voxcpm1.5-0.5b-cfg-qat-P-smoke-{fp16,q4_0,fsq_lm10}.gguf`。model-export 的显式路径用法见[实验检查点](../model-export/README.md#实验检查点)。

**导出**：`export_weights --dit-weights … --output`（621 张量）→ `verify_distill` 三腿 max|Δ|=0 → `export_gguf`（583 张量）→ `record_distill_dit --out --layout F` 生成 128 帧独立 FP32 参考，`checkpoint_sha256` 取自实际检查点。回归：默认检查点走显式路径生成的参考与 `assets/mock/references/cfg/k12_single_v1/dit.npz` 九个数组逐元素一致。`step_0000000` 经 `export_weights` 后与在役 `weights/cfg/k12_single_v1/unified.safetensors` 相比，617/621 张量逐位一致，4 个一维偏置共 12 个元素相差 ≤ 3e-8（F16 次正规预舍入，§0.3），GGUF 层面 91/91 一致。

**量化**（`quantize.cpp`，P 布局即默认 DiT 规则）：

| 产物 | keep-f16 | Q4_0 / Q8_0 / F16 | 大小 | 字节核对 |
|---|---|---|---:|---|
| `cfg-qat-P-smoke-q4_0` | 无 | 16 / 313 / 254 | 890.95 MiB | 非 DiT 492/492 对默认 `q4_0` 一致 |
| `cfg-qat-P-smoke-fsq_lm10` | `fsq,base-3,7,9,13,16,18,19,20,21,23` | 16 / 241 / 326 | 1025.01 MiB | 非 DiT 492/492 对 `dit_fsq_lm10` 一致 |

两者 DiT 91/91 互相一致；对在役 GGUF 只有 21 个可训练矩阵不同。`record_distill_dit --check --layout P` 识别布局 P（44/21/0）并逐张量同源通过；`ptq_replay --gguf` 对 QAT 产物字节对拍 91/91（quantize.cpp、ggml 0.9.7/0.22.0 `_ref`、gguf 包四方一致，`forward_value_ok`），即伪量化前向值就是产物字节。

**L0/L1/L2**：`run_qa.sh` 对 `cfg-qat-P-smoke-q4_0` L0 通过（最差值与在役相同），L1 13/15 同在役（`lm_hidden` 2.82e-2、`seam_fsq` 3.71e-2，非 DiT 字节一致所致），主机 L2 2 项 FAIL 同在役；`fsq_lm10` 变体主机 L2 与 QCS8550 L2 均 PASS。

**L4**（cond0 全部通过，stop=1）：

| 平台 | 模型 | 影子 | frame0 mu cos | 帧数 | 判定 |
|---|---|---|---:|---:|---|
| 主机 | `q4_0` | 全关 / 在役（x86 无 I8MM，二者相同） | 0.998857 | 125 | 未过（上游同默认版） |
| 主机 | `fsq_lm10` | 全关 | 0.999373 | 141 | 通过 |
| QCS8550 | `q4_0` | 三开关全 off | **0.999274** | 148 | 通过 |
| QCS8550 | `q4_0` | 在役（LM `cpu_q4+mlp`，prefill `cpu_q8`，DiT `cpu_q4+mlp`） | 0.998910 | 132 | 未过，与默认版同值 |
| QCS8550 | `fsq_lm10` | 全关 | 0.999239 | 133 | 通过（与 `dit_fsq_lm10` 同值） |
| QCS8550 | `fsq_lm10` | 仅 DiT `cpu_q4+mlp` | 0.999239 | 141 | 通过，`q8_copy=21`、四个转精度计数全 0 |

同一份默认策略 `q4_0` 在 QCS8550 全关时通过、开在役影子时失败，说明默认版 L4 未过的首帧 mu 偏差来自 LM MLP → Q4_0 的运行时影子，而不是文件里的 Q8_0。

**单分支 DiT 开环**（`voxcpm-dit-replay`，128 帧连续有限；① 对候选自身 FP32，② 对原冻结教师 `assets/mock/references/cfg/k12_single_v1/dit.npz`）：

| 平台 / 配置 | 模型 | 比较 | mean | min | 最差帧 |
|---|---|---|---:|---:|---:|
| 主机 影子 off | `q4_0` | ① | 0.996644 | 0.707163 | 13 |
| 主机 影子 off | `q4_0` | ② | 0.996652 | 0.707590 | 13 |
| 主机 影子 off | `fp16` | ① | 0.999995 | 0.999813 | 28 |
| 主机 影子 off | 在役 `q4_0` | 对在役参考 | 0.997378 | 0.708261 | 13 |
| QCS8550 全关 | `q4_0` / `fsq_lm10` | ① | 0.997331 | 0.710462 | 13 |
| QCS8550 全关 | `q4_0` / `fsq_lm10` | ② | 0.997349 | 0.710860 | 13 |
| QCS8550 仅 DiT 影子（或在役） | `fsq_lm10` / `q4_0` | ① | 0.997319 | 0.709873 | 13 |
| QCS8550 全关 | `fp16` | ① | 0.999995 | 0.999847 | 28 |

PyTorch 侧：伪量化前向对 FP32 主权重 mean 0.999656、min 0.964849@67（纯 Q8_0 误差，与 PTQ 回放一致）；端侧 ggml 输出对伪量化前向 ③ mean 0.997021、min 0.711454@13（执行差异）。**帧 13 在两类设备都复现，cos 0.707～0.710，max_abs 4.8；同源 F16 GGUF 两设备均 ≥ 0.9998；PyTorch 用相同 Q8_0 字节为 0.9997。** 该偏差需要 Q8_0 权重与 ggml F16 执行同时存在。I8MM 重排对通用 ggml 路径（同设备）逐帧 cos 差 max 9.8e-4@67、输出相对差 max 5.5e-2@46，帧 13 不受影响。

**RTF**（QCS8550，CPU5～7，3 线程，克隆音色，seed 42，10 步，0.85 倍速，三轮交错取中位，板温 50～54 °C，同配置三轮 WAV 逐字节一致）：

| 配置 | 模型 | 帧数 | Prefill | Decode | 合计 | 变速后时长 | RTF 中位数 | DiT p50 | 有效性 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| 仅 DiT 影子（重排 21 Q8_0） | `fsq_lm10` | 30 | 1797 ms | 12846 ms | 14648 ms | 5.645261 s | **2.595** | 332 ms | L4 通过，有效 |
| 三开关全 off | `fsq_lm10` | 29 | 1805 ms | 15909 ms | 17714 ms | 5.447846 s | **3.252** | 447～451 ms | L4 通过，有效 |
| 在役影子 | `q4_0` | 28 | 435 ms | 11660 ms | 12095 ms | 5.261066 s | 2.299 | 331 ms | L4 未过，仅作性能记录 |

对照在役记录：`dit_fsq_lm10` 全关 RTF 6.106（30 帧，decode 32733 ms），默认 `q4_0` 在役影子 2.287。同上游全关下，DiT 的 21 个 MLP 由 F16 换成 Q8_0 后每帧解码由约 1091 ms 降到约 549 ms；再开 DiT 影子重排后 DiT 本身由 447 降到 332 ms。prefill 与 LM 侧的 1.3 s 差距来自 `fsq_lm10` 保留的 F16 层，不在本工程范围。

### 0.7 训练保护、F1 与帧 13 归因（2026-12-21）

按[退化分析 §5](docs/training-P-lr1e-6-degradation.md) 实施，细节见其 §7，完整数据表（评估史、训练 Lv、逐步 cos、`vel_on_traj`、校准逐批、帧 13 逐步与逐算子）见其 §8。

- **预检和续训**　首次训练显式指定的 `--step0_baseline` 无法读取时预检失败，省略时才现算。续训要求 `latest.pt` 中的初始教师文件 SHA-256、`--seed` 和 `--batch_size` 与本次一致。缺少这些信息的旧检查点无法恢复训练，预检退出 4。
- **单步对照和选模**　`--lambda_traj 0` 跳过轨迹校准、训练展开和 Ltraj 越界检查。开发集仍完整展开 10 步，按有效样本汇总轨迹指标，`worst_idx` 保留原始索引。开发集掩码全空时预检失败。
- **训练保护**：损失与梯度在优化器和调度器更新前检查；Lv 上限只查 Lv，各窗口 Ltraj 上限由 `dit_qat.calib` 在固定 PTQ 批次上校准（`--ltraj_bounds`，缺省 step 0 现算），只查未乘 λ 的值，同一窗口连续 `--ltraj_strikes`（默认 3）次越界才停；停训不写入失败步的更新，续训恢复基准与计数。已更新过权重且缺少 `first_lv` 的旧检查点无法安全续训，预检退出 4。若用 `--stop_after` 在单步阶段暂停且检查点没有轨迹上限，续训进入轨迹阶段前须通过 `--ltraj_bounds` 提供初始权重的校准结果。首轮退出批次在新口径下不再误报。
- **校准**（`runs/ptq/P/ltraj_bounds.json`）：10:0 窗口 Ltraj 均值 1.58e-4、上限 3.60e-3，‖∇Ltraj‖=1.39 为 ‖∇Lv‖=0.0385 的 36 倍；短窗口的梯度可忽略。C1 的 λ 沿用 0.05（10:0 步的轨迹梯度约为 Lv 的 1.8 倍，按窗口抽样期望约 1/3）。
- **F1**：`scalefix.py` 冻结每块初始 F16 极值元素、夹住其余权重，每次验证按 ggml 规则重量化确认尺度变化率为零；`--fix_block_scale`。`encode_stats.py` 输出 §3.5 五项比例。
- **新指标**：`vel_on_traj` 为教师轨迹各求解点上的速度误差，与固定插值输入的 `lv_on_grid` 分开。
- **帧 13 已定位**：ggml 对量化权重矩阵乘输入做动态 Q8_0 量化（每 32 元素一块，d = max\|x\|/127 落盘 F16，取整到 int8）。主机与 QCS8550 的逐步转储（`VOXCPM_DIT_STEP_DUMP`）都显示首个明显偏离在第 6 步（t=0.707 评估，cos 0.9992 / 0.9986，max\|Δ\| 0.16 / 0.22），第 5 步已有 4 倍跳变，此后沿另一分支放大到 0.71；F16 权重路径全程 1.000000。PyTorch 只给 21 个 Q8_0 矩阵加入同口径激活量化（`step_dump --emulate_act`）即与 ggml 逐步贴合（帧 13 ≥ 0.9997，128 帧非混沌帧终点均值 0.99997）；单独启用任一矩阵都停留在基线分支，是叠加效应。结论：该误差与权重字节无关，仅权重伪量化的 QAT 看不到；继续 QAT 应在前向加入激活伪量化。
- **四组短程对照**（各 2000 / 1000 步，每 200 步评估开发集前 19,968 个 patch（当时丢弃尾批，现已保留全部 20,152 个），`runs/{B1,B2,C1,F1}`）：lr 1e-7 单步（B1）终点 cos p1 0.9821 → 0.9957、rel_l2 −46%、Lv@0.7 −69%、最差样本 0.588 → 0.757，训练 Lv 单调下降；lr 3e-7（B2）200 步后回落到 0.9873，与首轮同模式；加固定块尺度（F1）与 B1 前 1400 步一致，末段略优（0.9959，尺度变化率 0，权重值改动只有 B1 的 1/5）；轨迹损失 λ=0.05 从 step 0（C1）同步数 p1 0.9908 低于 B1 0.9946，每步约 7 倍耗时，不采纳。四组均未被保护判据停训。细节见[分析 §7.5](docs/training-P-lr1e-6-degradation.md)。

### 0.8 激活伪量化训练与 W8A8 短程对照（2026-12-22）

按[W8A8 方案](docs/qat-w8a8-plan.md) §3～§4 实施，完整数据表与判定见其 §6。旧 `runs/` 产物已清理，基线与对照全部重建。

- **激活伪量化**（`--act_mode ggml`）：量化权重矩阵乘入口做动态 Q8_0 分块、F16 权重入口做 F16 舍入，STE 对输入恒等，口径与帧 13 归因用的 x86 模拟逐位一致（`tests/test_act_quant.py` 在 tiny 与真实模型、三种布局上固定）。训练、第零步基线、开发集评估、Ltraj 校准共用同一模式并记录 `act_mode`，不一致即预检失败；`validate` 另算另一条路径存入 `alt`，`--select_path alt` 可按另一条路径选 `best/`。`DevEvaluator` 缓存教师在自身轨迹与 t 网格上的速度（与学生无关），评估前向数 −37%。
- **P / M / A 两路径 PTQ**（开发集 20,152 patch）：含激活 p1 分别为 0.9748 / 0.9649 / **0.9207**（仅权重 0.9824 / 0.9796 / 0.9578），激活处理使第零步 Lv 增至 3.1～3.4 倍；M→A（32 个注意力矩阵）贡献主要退化（p1 −0.044、Lv@0.7 +92%）。A-PTQ 不满足直接评审条件。字节对拍三布局 91/91。
- **六组 2,000 步对照**（含激活路径，主口径）：

| 组 | 配置 | 含激活 p1 / rel_l2 @2000 | 仅权重 p1 / rel_l2 @2000 | 训练 Lv |
|---|---|---|---|---|
| P-W | P，仅权重，lr 1e-7（= B1） | 0.9848 / 1.457e-2 | 0.9957 / 8.40e-3 | 8.2e-5 → 2.0e-5（−76%） |
| P-ACT | P，激活 STE，lr 1e-7 | 0.9816 / 1.542e-2（best@800 0.9856 / 1.523e-2） | 0.9883 / 1.159e-2 | 2.5e-4 → 2.1e-4（−18%） |
| A-W | A，仅权重，lr 1e-7 | **0.9466 / 2.322e-2** | **0.9907 / 1.151e-2** | 1.4e-4 → 3.2e-5（−76%） |
| A-QAT-1 | A，激活 STE，lr 1e-7 | 0.9301 / 2.496e-2 | 0.9742 / 1.618e-2 | 4.7e-4 → 4.0e-4（−15%） |
| A-QAT-2 | A，激活 STE，lr 3e-8 | 0.9505 / 2.375e-2 | 0.9803 / 1.485e-2 | 4.8e-4 → 4.1e-4 |
| A-QAT-3 | A，激活 STE，lr 1e-7，固定块尺度 | 0.9312 / 2.555e-2 | 0.9667 / 1.729e-2 | 4.6e-4 → 4.0e-4 |

- **激活 STE 无增益**：两种布局上仅权重训练在含激活路径的每次评估都领先，训练 Lv 降 76% 对 15%～18%。STE 对激活取整传恒等梯度，权重只能在量化后的输入上拟合教师，可补偿的是激活量化误差的偏置部分；该误差主要是输入相关的零均值噪声，构成权重无法消除的底噪。仅权重训练的收益会迁移到含激活路径（P rel_l2 1.93 → 1.46e-2，A 3.03 → 2.32e-2）。
- **A 不投入长训**：训练后含激活 rel_l2 仍比未训练的 P 高 20%、比 P-W 高 59%，且板端收益本轮无数据。lr 3e-8 对激活 STE 组略有益，固定块尺度在激活 STE 下无益。
- **配方**：P 布局完整训练用仅权重 + lr 1e-7 + `--fix_block_scale` + 单步目标 + `--select_path alt`。剩余的含激活误差（训练后仍约为仅权重路径的 1.7 倍）是动态 Q8_0 激活量化本身的底噪，若要进一步压低需在推理侧减少激活量化点，而非继续训练。
- 吞吐（RTX 5060 Ti，B=256）：P-W 4.4 it/s、P-ACT 4.2、A-W 3.72、A-QAT 3.57，峰值显存 4.4～5.3 GB；全开发集评估（主 + alt）约 2.4 min。

### 0.9 P-full 完整训练与部署（2026-12-22）

**默认部署已选定 P-full + A12**。使用下表的 `fsq_mat19_gptq149_a12` 和 DiT MLP 重排。QCS8550 克隆样音试听认可，主机与板端复验见[性能与验收](../docs/performance-and-acceptance.md)。原版 A12 可用 `--profile a12` 回退。

P 布局完整训练按 §0.8 配方跑完，`runs/P-full/final` 为第 28,620 步（`--num_iters auto`），sha256 `195b5397…`。运行目录只保留 `final/`，`best/`、`latest.pt` 与 `--snapshot_steps` 中间快照未随目录保留，部署用 `final`（终点含激活 p1 0.988918 已优于任何短程对照）。

| 口径 | 终点 cos mean / p1 / min | rel_l2 mean | 开发集 |
|---|---|---|---|
| 仅权重（训练路径） | 0.999791 / 0.998788 / 0.696982 | 4.962e−3 | 20,152 patch |
| 含激活（`alt`，`--select_path alt` 选模口径） | 0.999231 / 0.988918 / 0.629681 | 1.310e−2 | 同上 |

固定块尺度全程尺度变化率 0；编码变化 q_changed 4.28%、d_changed 0。第零步 Lv 8.2315e−05，Lv@0.7 降至 1.3481e−05。

**导出**（model-export 显式路径，命令见[实验检查点](../model-export/README.md#实验检查点)）：

```bash
EXP=P-full
CKPT="../dit-qat-distill/runs/$EXP/final/model.safetensors"
A="../assets/weights/cfg-qat/$EXP"
REF="../assets/mock/references/cfg-qat/$EXP/dit.npz"
MODEL="../models/voxcpm1.5-0.5b-cfg-qat-$EXP"
python -m tools.export_weights --dit-weights "$CKPT" --output "$A/unified.safetensors"
python -m tools.verify_distill --dit-weights "$CKPT" --weights-dir "$A"
python -m tools.export_gguf --weights-dir "$A" --model-name "VoxCPM1.5-0.5B-Distill-QAT-$EXP-fp16" --output "$MODEL-fp16.gguf"
python -m tools.record_distill_dit --dit-weights "$CKPT" --weights-dir "$A" --out "$REF" --gguf "$MODEL-fp16.gguf" --layout F
```

`verify_distill` 三腿 max\|Δ\|=0（阈值 1e−6）；开环参考 142 帧（当前录制，sha256 `8c3af789…`），与 2026-12-20 的 128 帧录制不同批，历史帧号不通用。

**量化**（quantization，P 布局即 DiT 默认规则：第 1～7 层 SwiGLU 21 个矩阵 Q8_0，其余 44 个 F16）：

| 产物 | keep-f16 | Q4_0 / Q8_0 / F16 | 大小 | sha256 |
|---|---|---|---:|---|
| `cfg-qat-P-full-fp16` | — | 0 / 0 / 583 | 1,615.05 MiB | `673fa660…` |
| `cfg-qat-P-full-q4_0` | 无（默认策略） | 16 / 313 / 254 | 890.95 MiB | `d7cbb2f4…` |
| `cfg-qat-P-full-fsq_mat19` | mat19 去掉 `dit` 组 | 16 / 292 / 275 | 924.35 MiB | `b5bcaaf5…` |
| `cfg-qat-P-full-fsq_mat19_gptq149_a12` | 同上 + GPTQ 编码 | 16 / 292 / 275 | 924.35 MiB | `ba2be68c…` |
| 对照 `cfg-k12_single_v1-fsq_mat19_pdit`（基线学生 DiT） | 同 mat19 | 16 / 292 / 275 | 924.35 MiB | `e159e2a3…` |

上游分组与在役 `dit_fsq_mat19` 一致（去 `dit` 保留组，DiT 走 P 布局）；GPTQ 变体由 [build_gptq149_a12_pfull.py](../quantization/build_gptq149_a12_pfull.py) 生成，149 个 Q8_0 投影的 GPTQ 编码与原版 A12 逐字节一致，只有 DiT 换成 QAT 权重。**字节归因**：P-full 与 PTQ 对照只有 21 个 DiT SwiGLU 矩阵不同，其余 562 张量逐字节一致；与原版 A12 差 21 个 DiT + 149 个 Base LM 投影。

`dit_qat.ptq_replay --layout P --ckpt runs/P-full/final/model.safetensors --gguf` 对产物字节对拍 91/91 全通过（两份 ggml 与 gguf 包四方一致，`forward_value_ok`），即部署用的 DiT 字节就是伪量化前向值。

**QA**（quantization/run_qa.sh，主验收轨为结论来源）：

| 产物 | L0 | L1 主轨 | 单步辅验 | 主机 L2 |
|---|---|---|---|---|
| `fsq_mat19` | 通过 | 通过 | 通过 | PASS（0 FAIL） |
| `fsq_mat19_gptq149_a12` | 通过 | 通过 | 通过 | PASS（0 FAIL） |
| `q4_0`（默认上游） | 通过 | 13/15，`lm_hidden` 2.82e−2、`seam_fsq` 3.71e−2 | 通过 | 2 项 FAIL（`lm_hidden`、`residual_hidden`） |

默认上游的 L1、L2 结果与在役默认 `q4_0` 逐项相同：这两项超差来自上游 LM 量化，与 DiT 无关，换 DiT 权重不改变。

**L2 / L4**（原始 `assets/mock/` 整包，`--x0-dir captures/`，三开关按配置）：

| 平台 | 产物 | 影子 | frame0 mu cos | 帧数 | 判定 |
|---|---|---|---:|---:|---|
| 主机 | `fsq_mat19` | 全关 | 0.999461 | 153 | 通过 |
| 主机 | `fsq_mat19_gptq149_a12` | 全关 | 0.999386 | 128 | 通过 |
| 主机 | PTQ 对照 | 全关 | 0.999461 | 135 | 通过 |
| QCS8550 | `fsq_mat19` | 三开关全关 | 0.999377 | 128 | 通过 |
| QCS8550 | `fsq_mat19` | DiT `cpu_q4`+`mlp` | 0.999377 | 132 | 通过，`q8_copy=21`，转精度计数全 0 |
| QCS8550 | `fsq_mat19_gptq149_a12` | DiT `cpu_q4`+`mlp` | 0.999335 | 136 | 通过，同上 |
| QCS8550 | PTQ 对照 | 三开关全关 | 0.999377 | 136 | 通过 |
| QCS8550 | 原版 A12 | 三开关全关 | 0.999335 | 129 | 通过，与文档记录的 A12 值一致 |

板端 DiT 影子派生为 `request=cpu_q8 scope=mlp`：21 个 Q8_0 矩阵重排到九列内核（`I8MM=1 Q8_0x9`），`q8_to_q4`/`f16_to_q4`/`f16_to_q8` 计数全 0，不改精度。六形状的加权边界与 `cpu=5,6,7` 映射检查通过。

**单分支 DiT 开环**（142 帧，对冻结教师 `assets/mock/references/cfg/k12_single_v1/dit.npz`）：

| 平台 | 模型 | mean | min | 最差帧 |
|---|---|---:|---:|---:|
| 主机 | P-full Q8_0 | 0.999934 | 0.996916 | 23 |
| 主机 | PTQ 对照 Q8_0 | 0.999899 | 0.996760 | 23 |
| 主机 | P-full 对自身 FP32 | 0.999902 | 0.997306 | 23 |
| 主机 | P-full FP16 DiT | 0.999969 | 0.999520 | 13 |
| 主机 | 基线学生 FP16 | 1.000000 | 0.999987 | 21 |
| QCS8550 | P-full Q8_0 | 0.999943 | 0.998634 | 16 |
| QCS8550 | PTQ 对照 Q8_0 | 0.999920 | 0.998126 | 13 |

QAT 相对同上游 PTQ 的收益稳定且两端一致（mean 0.999899 → 0.999934、0.999920 → 0.999943），最差帧同在 23/16/13 附近。当前录制没有 §0.6 的帧 13 灾难帧（cos 0.707），该现象与录制批次相关，不是权重问题。

**RTF**（QCS8550，CPU5～7 performance，3 线程，克隆音色，seed 42，10 步，tempo 0.85，四组交错各五轮取中位，温度 27.7～41.6 °C）：

| 组 | 短句 RTF | 长句 RTF | 短句 decode ms | 长句 decode ms |
|---|---:|---:|---:|---:|
| P-full + DiT 影子 | 1.324566 | 1.230054 | 5,896 | 18,968 |
| P-full + GPTQ 上游 + DiT 影子 | 1.318325 | 1.223987 | 5,865 | 18,873 |
| PTQ 对照 + DiT 影子 | 1.301857 | 1.241096 | 6,510 | 17,070 |
| P-full 三开关全关 | 2.113852 | 2.002342 | 9,821 | 32,346 |
| 原版 A12 三开关全关 | 1.812484 | 1.758185 | 8,911 | 24,806 |

DiT 影子（九列内核重排）把 P-full 的短句 RTF 从 2.113852 降到 1.324566；与原版 A12（全 F16 DiT、三开关全关）相比短句低 26.9%、长句低 30.0%。QAT 权重不带来额外耗时：与同上游 PTQ 对照的差异落在轮间波动内（两组生成的音频长度不同，RTF 分母随之变化；同一配置跨两轮会话差 0.6%）。GPTQ 上游变体与 mat19 上游差 0.1%，见[性能文档](../docs/performance-and-acceptance.md#p-full-部署候选)。

**结论与未测项**。P-full 让 DiT 以 Q8_0 布局上线：模型比原版 A12 小 78.71 MiB，板端 RTF 低约三成，开环误差优于同布局 PTQ。尚未测：多文本 CER/WER、SIM、DNSMOS 与多音色克隆；停止位置（板端 132 帧 vs 原版 A12 129 帧，录制为 142 帧）需在多文本评测中确认没有过早停止；含激活路径余下的底噪（§0.8）需在推理侧减少激活量化点才能进一步压低；SM6650 尚未上板。

## 1. 先隔离两种误差

- **首帧 mu 来自上游。** [默认量化版](../quantization/README.md#验收快照)的 L1 有 `lm_hidden`、`seam_fsq` 超差，主机 L2 未过，主机与 QCS8550 的 L4 首帧 mu cos 分别为 0.998857 和 0.998910。首帧 mu 在 DiT 前生成，更新 DiT 无法修复。该版只用于定位问题。
- **DiT 本身也有风险。** [主机开环索引 13](../docs/quantization-qa.md#67-cfg-单分支-dit-专项验收)已有明显偏差。固定 mu、cond、x0 比较全 F16、现有混合精度与新方案，逐步找出首次偏离。录制数据只做回归，不据此训练、选模或定门槛。
- **九列性能需要重测。** 每轮 1 个条件 token、4 个 cond 和 4 个带噪 latent，单分支求解 10 步。旧五列内核不命中。[QCS8550 记录](../docs/architecture.md#74-qcs8550-复测记录voxcpm152026-12-20)中默认版每轮 418 ms，DiT 占 332 ms，RTF 2.287 因 L4 失败仅供诊断。通过 L4 的 `dit_fsq_lm10` 三开关全关，RTF 6.106，须重新拆分耗时。两行的差值不能归因于 DiT。

每轮音频为 7056 / 44100 = 160 ms，0.85 倍速后约 188.2 ms。按每句 N 轮估算，实时所需的 DiT 平均预算约为 `188.2 − (prefill + 非 DiT decode) / N` 毫秒。若该值非正，单独优化 DiT 无法达到实时，应另立上游性能实验。最终 RTF 用实际 WAV 时长。

### 1.1 已知问题：闭环生成中 DiT 量化误差可能触发 FSQ 格点翻转

**状态（2026-12-21）：机制已知，当前 DiT 候选的闭环影响待验证。** Base LM 的输出经 FSQ 输入投影后执行 `round(9 × tanh(x)) / 9`。当 `9 × tanh(x)` 接近半整数时，很小的扰动就可能使取整结果改变一格，对应归一化特征跳变 1/9。即使上游权重完全相同，DiT 生成的 latent 偏差也可能经 FeatEncoder → Base LM 触发 FSQ 翻转，改变下一轮 mu，影响后续生成。

当前训练从 [LMDB](dit_qat/data.py) 读取预计算的 mu 和 cond，固定输入的开环回放也不执行上述反馈路径。因此，闭环翻转无法解释 [runs/P 的开环退化](docs/training-P-lr1e-6-degradation.md)。仅训练 DiT 时，对预计算条件附加上游 FSQ 边界损失无法向 DiT 参数传递梯度。

若开环表现稳定但闭环合成退化，固定 `fsq_lm10` 上游、影子配置、文本、克隆提示和逐轮噪声，仅替换 DiT。以 F16 DiT 为参照，先核对首帧 mu，再逐轮比较 latent 误差、FSQ 取整编码翻转率（不同编码数 / 对齐的音频位置编码总数）和下一轮 mu 余弦相似度，记录首次翻转位置及停止轮次。结合 CER 和音质判断影响，单次翻转不足以判定合成退化。

## 2. 对照组和实验顺序

已从本机 `*-dit_fsq_lm10.gguf` 核对，除 DiT 外相对默认版恢复了 FSQ 两个投影和 BaseLM 第 **3、7、9、13、16、18、19、20、21、23** 层的 70 个矩阵（从 0 计）。各组锁定全部 492 个非 DiT 张量的名称、形状、类型和数据字节。完整 GGUF 共 583 个张量，基线 F16 / Q8_0 / Q4_0 为 347 / 220 / 16。

表内只计 DiT 的 65 个二维权重。Q8、Q4 均指 ggml 的 `_0` 格式。26 个一维张量和 9 个顶层矩阵始终 F16，后者包括输入、条件、输出三个投影及 time、delta_time、cfg 三个 MLP 各两个矩阵。首轮聚焦每层处理九列的 decoder，保留条件路径精度。

| 组别 | 第 0 层 SwiGLU ×3 | 第 1～7 层 SwiGLU ×21 | Q/K/V/O ×32 | 二维 F16 / Q8 / Q4 |
|---|---|---|---|---|
| F 全浮点 DiT 基线 | F16 | F16 | F16 | 65 / 0 / 0 |
| P 当前 DiT 策略 | F16 | Q8 | F16 | 44 / 21 / 0 |
| M 全部 SwiGLU Q8 | Q8 | Q8 | F16 | 41 / 24 / 0 |
| A 全部 decoder Q8 | Q8 | Q8 | Q8 | 9 / 56 / 0 |
| B 保护首层 MLP | Q8 | Q4 | Q8 | 9 / 35 / 21 |
| C 全部 SwiGLU Q4 | Q4 | Q4 | Q8 | 9 / 32 / 24 |

1. **先跑 F 和 P。** F 复用已导出的候选。P 可在同源 FP16 上用现有量化器的 `--keep-f16 fsq,base-3,base-7,base-9,base-13,base-16,base-18,base-19,base-20,base-21,base-23` 单独生成。P 只继承默认版的 DiT 布局。若 P 已有收益但尾部误差突出，先做 P-QAT。
2. **再测 M、A 的 PTQ。** P→M 隔离第 0 层 MLP，M→A 隔离注意力。若 M 出现明显退化，补测 P 加 32 个 Q8 注意力矩阵，保留第 0 层 MLP 为 F16。按实际九列矩阵形状统计调用次数、耗时、内核和回退。若未提速，先检查计算路径，暂停该布局训练。
3. **最后评估 B、C。** A→B 只改变后七层 MLP，B→C 只改变第 0 层。先测 PTQ，Q4 相对合格 Q8 方案有额外收益才训练。L4 失败时只能做算子计时和开环诊断，不能使用其音频或 RTF。每组 PTQ 和 QAT 从同一检查点起步，跨布局续训另列。
4. **按板决策。** 达到质量要求的 PTQ 可以直接进入评审。QAT 必须与同布局 PTQ 比质量、与 F 和最佳合格候选比 RTF。保留完整结果，包括失败项。若没有合格候选，维持仓库现状，F 仅是实验基线。

所有组显式设置 `VOXCPM_DIT_QC=off VOXCPM_PREFILL_QC=off VOXCPM_LM_QC=off`，防止恢复的 F16 被再量化。核实无影子派生。常规在役影子复验另列，仍要求 `q8_copy=21` 且所有转精度计数为 0。M～C 是待评审的离线实验策略，不改变[蒸馏精度保护](../inference/src/dit-qc.h)，不借用影子开关实现。若要加速重排，另行评审同型重排范围并重跑全链验收。

## 3. 数据和训练

计划新增独立 uv 子工程，先激活本目录的 `.venv`。复用 [cfg-distill](../cfg-distill/README.md) 的 LocDiT、LMDB 读取和检查点格式。导出、量化、推理仍独立构建。

- 教师和学生均严格加载 `/data/models/voxcpm1.5-0.5b-distill/k12_single_v1/final/model.safetensors` 的 91 个张量。本机 SHA-256 为 `0b5c9f2ebc1cc2e46363e3209ee3b0ab7acca04e2203dd9b52a5dee6de1b464e`，与 `assets/mock/references/cfg/k12_single_v1/dit.npz` 一致。保留已学得的 cfg_mlp，不再零初始化。教师冻结、eval、无梯度、FP32 单路前向。学生只更新表中目标量化矩阵，其余参数冻结。
- 根目录 `/data/datasets/cfg-distill/voxcpm1.5/` 下，`lmdb-v2-k12` 训练集有 3,663,405 个 patch，`lmdb-v2-k12-val` 有 500 句、20,152 个 patch。核对元数据、清单摘要、重复文本和续跑重复块。读取 BF16 后转 FP32，检查 44.1 kHz、mu [1024]、cond 和 x1 [64,4]、mask [1,4]。按原始语句划分，避免相邻 patch 或相同音频跨集。
- 已使用的验证集只作开发集。另从未参与训练和选模的 K12 新语句建立独立校准、盲测清单，按教材来源去重，覆盖中英文、标题、正文及长句。若缓存无法追溯语句，按清单另建缓存。K12 为单音色，另留多音色克隆样本检查泛化，CV3-Eval 仅作通用对照。

### 训练目标

令 D 为冻结蒸馏教师，S 为伪量化学生。两者共享 mu、cond、w=2、零 dt 嵌入。损失 `E(e) = sum(mask * e²) / (64 * sum(mask))` 在整个批次上计算，空掩码跳过并计数。

1. **单步速度场。** 均匀采样 t，标准高斯噪声 z，取 `x(t) = (1−t) x1 + t z`。最小化 `Lv = E(S(x(t),t) − D(x(t),t))`，按 t 分桶报告。教师已包含 CFG，不再组合双分支。
2. **多步轨迹。** 对齐[参考求解器](../model-export/tools/verify_distill.py)和[端侧实现](../inference/src/unified-cfm.cpp)，FP32 网格从 1 到 0，10 步、sway=1、distill_use_dt=False。实际更新 `x_next = x − (t − t_next) v`。先从教师轨迹同一点展开连续 2、4 步窗口，覆盖前后段，再从同一 z 展开完整 10 步。双方各自递推，窗口内不重置学生。取各步 `E(x_S − x_D)` 均值为 Ltraj，优化 `Lv + λ Ltraj`。开发集比较 λ=0 与 1，记录末步相对 L2、各步 cos 和最差样本。显存不足时先用梯度检查点、微批次及梯度累积，验证始终完整展开。

首轮建议 AdamW、学习率 1e−6、有效批量 256、每 500 次更新验证，按实际训练集 `floor(2N/256)` 固定总步数（当前 28,620），前半单步，后半联合。先独立做小批量显存和吞吐测试。开发集固定噪声，按 10 步终点 cos 的第 1 百分位从高到低选模，同分取相对 L2 更低者，保留第零步、最佳、末步。

关闭全部舍入时师生须一致，打开时第零步须对齐同布局 PTQ 模拟。固定首批和随机种子，以独立 PTQ 回放建立该布局首步 Lv 基准，偏离 ±10% 停训核查。原 CFG 蒸馏首步 0.093 对应另一损失。检查梯度、冻结参数哈希、非有限值和断点复现。优化器、调度器、采样位置及随机状态单独保存，导出只交付原键名的浮点权重。

## 4. 让伪量化与 GGUF 一致

学生维护 FP32 主权重。前向先模拟导出 F16 舍入，再转 FP32，沿每行内积维连续分块，每块 32 个元素。使用 `W + stop_gradient(dequant(quant(fp16(W))) − W)` 实现直通估计（STE），前向实际值须与反量化值核对。F16 组只做 F16 舍入。每个目标都直接从该学生的 F16 权重生成，禁止先量 Q8 再转 Q4。

| 路径 | 需要复现的细节 |
|---|---|
| Q8_0 | d = max(abs(W)) / 127，按参考实现乘倒数再 roundf，半整数向远离零方向取整 |
| Q4_0 | 选绝对值最大且最先出现的带符号值 m，d = m / (−8)，乘倒数后加 8.5、截断、限幅，索引 i 和 i+16 分别存低、高四位 |
| 共同规则 | 编码使用 FP32 尺度，反量化使用实际落盘的 F16 尺度。零尺度的倒数按 0 处理，检查有符号零，拒绝非有限值和不满足分块条件的形状 |
| 激活 | 先测仅权重，再按目标 ARM 内核在量化矩阵乘入口模拟动态 Q8 分块。分开核对九列批处理和剩余列的舍入、尺度及累加差异。保留残差、归一化和求解器的原始精度，不引入可学习的板端尺度 |

以全零、正负同幅极值、半整数边界、离群值和真实权重做单测。分别调用量化 ggml 0.9.7 与推理 ggml 0.22.0 的参考实现，校验编码、F16 尺度和打包字节完全一致，另核对反量化结果。两份 ggml 禁止互相同步。ARM 实际矩阵乘按层对拍，记录首个偏差位置，区分权重字节、激活量化和浮点累加误差。

## 5. 工程交付与验收顺序

每次实验分配独立目录，记录提交、设备、构建参数、随机种子、数据和检查点摘要、逐张量类型清单、GGUF 与参考包摘要。保留原模型和原始 mock 整包。以下新增接口均为设计项。

| 工程 | 需要交付或扩展的能力 |
|---|---|
| dit-qat-distill | 量化单测、固定输入 PTQ 回放、训练与恢复、开发集逐步指标、91 张量的 model.safetensors |
| [model-export](../model-export/README.md#cfg-单分支-dit-开环参考) | 显式指定学生、独立输出目录和参考路径，扩展 record_distill_dit 的类型校验，生成同源 FP16 GGUF 和独立 FP32 参考 |
| [quantization](../quantization/README.md) | 对 M～C 新增显式策略及标识，按全名选择目标类型，拒绝与 keep-f16 冲突的设置。dry-run 和写盘后检查全量清单、张量数、字节以及非 DiT 一致性 |
| [inference](../inference/README.md) | 先用原精度、影子全关路径，核对实际类型和九列执行内核。实验策略与模型标识不符时拒绝计入。保留逐帧 CSV、分模块耗时和完整日志 |
| [eval](../eval/README.md) | 先完成 1.5 迁移，核实 44.1 kHz、参考特征 [T,4,64]、转写、分句和评分重采样。迁移完成前闭环质量标为待验 |

### 验收清单

1. **导出和量化。** 各工程使用各自激活的 uv 环境。`python -m tools.verify` 核对官方六腿，蒸馏候选另用 `tools.verify_distill` 与同源浮点检查点对拍，最大绝对误差 ≤ 1e−6。量化构建 `-DGGML_OPENMP=OFF`，用 `run_qa.sh` 跑 L0/L1，主验收只用原始 `prefill.npz`（T=141）。任何失败均保留，禁止事后调门槛。
2. **主机和每块板的 L2/L4。** 换构建或配置后用原始 `assets/mock/` 整包，L2 要求 `voxcpm-prefill-forward` 退出码 0。L4 用 `tts-bin --timesteps 10 --x0-dir ../assets/mock/captures`，检查 cond0、首帧 mu cos ≥ 0.999、latent 和正常停止。相同上游的首帧 mu 若变化，先查非 DiT 字节、影子及输入。L4 未过的音频和 RTF 无效。
3. **单分支 DiT 开环。** 按同批 `manifest.json` 的 `num_frames` 取 N 帧，固定索引 0 至 N−1 的全部输入，三组比较分别为端侧对原冻结教师（行为保真）、对候选自身 FP32（同源量化误差）、对伪量化前向（执行差异）。逐帧检查索引、有限值、latent cos 和最大绝对误差，报告均值、第 1 百分位、最低值和索引。并列 F、P、PTQ、QAT 在各自最差帧上的结果，追踪 10 步误差。复查 §0.6 的索引 13 时须使用当时的 128 帧录制，更换录制后同一索引的输入可能不同。缺帧、重复或非有限值直接失败。另用多语句、多音色独立校准，遵守[专项验收](../docs/quantization-qa.md#67-cfg-单分支-dit-专项验收)，不移植旧模型阈值。
4. **闭环质量。** 仅用 `tts-bin` 克隆，关闭变速，固定提示特征、转写、文本、种子和 10 步参数。用 `eval_all.sh` 分语言计算 CER/WER、SIM、DNSMOS，逐句配对报告变化及静音、重复、漏读、过早或超长停止。K12 主评，CV3 单列。`device_eval.sh` 仅用于 SM6650。
5. **性能。** 同一构建、同一克隆输入，显式指定三开关全关、`--backend cpu --threads 3 --timesteps 10 --enable-time-stretch --tempo 0.85`，使用 `../assets/out/zero_shot_prompt_feat.npz` 与 `../assets/zero_shot_prompt.txt`。QCS8550 用 `OMP_NUM_THREADS=3 taskset -c 5-7`，SM6650 用 `OMP_NUM_THREADS=3 taskset e0`，performance 锁频，记录温度和降频，测后恢复 walt。每句各组交错至少三轮，取回 WAV 与日志，按板报告后端、绑核、线程、prefill、decode、合计、轮数、DiT 毫秒/轮、变速后时长及 RTF 中位数。RTF = (prefill + decode) / 变速后时长，排除加载、建图和预热。核对停止长度，九列无需五列行分配报告。

**放行条件。** 最终盲测前，用独立校准集和重复测量冻结质量容差、开环异常判据及最小有意义的 RTF 改善，记录校准依据（D9）。任何必需项缺失、异常帧未解释、质量越界或收益落在波动内，均不推荐替换。实验通过后仍需单独评审默认策略和运行时约束变更。
