# 模型变体与产物命名

[两阶段蒸馏](distillation.md)中，文件名记录来源和实验，精度以 GGUF 内实际张量类型为准。下表省略统一前缀 `models/voxcpm1.5-0.5b-`。

| 文件名后半段 | 模型来源 | DiT 布局 | 用途 |
|---|---|---|---|
| `official-fp16.gguf` | 官方双分支 | 全 F16 | 官方对拍 |
| `cfg-k12_single_v1-fp16.gguf` | CFG 学生 | F | 第一阶段 FP16 基准 |
| `cfg-k12_single_v1-q4_0.gguf` | CFG-PTQ | P | 默认量化，对拍未通过 |
| `cfg-k12_single_v1-dit_fsq_mat19_gptq149_a12.gguf` | CFG-PTQ | F | 回退预设 `a12`，原版 GPTQ149-A12，三个影子开关全关 |
| `cfg-k12_single_v1-dit_fsq_lm10.gguf` | CFG-PTQ | F | 旧部署对照，三个影子开关全关 |
| `cfg-qat-P-full-fp16.gguf` | CFG-QAT | F | P-full 同源 FP16 基准 |
| `cfg-qat-P-full-fsq_mat19_gptq149_a12.gguf` | CFG-QAT | P | 默认 `deploy`（`pfull-a12`），与 R0、AB、P1-A 共用模型，DiT 仅重排 21 个 Q8_0 |

`official`、`cfg`、`cfg-qat` 标记训练来源。后两类带检查点或实验名，最后一段标记量化策略。新实验使用独立名称，避免覆盖同名 QAT 产物。自定义文件名运行 `quantization/run_qa.sh` 时显式传入同源 `FP16_GGUF`。

## 路径与来源

| 来源 | 统一权重目录，位于 `assets/weights/` | 开环参考，位于 `assets/mock/` |
|---|---|---|
| 官方 | `official/` | 原始 `captures/` 和 `manifest.json` |
| CFG | `cfg/k12_single_v1/` | `references/cfg/k12_single_v1/dit.npz` |
| CFG-QAT | `cfg-qat/<实验名>/` | `references/cfg-qat/<实验名>/dit.npz` |

统一权重文件均为 `unified.safetensors`。CFG 检查点保留在 `/data/models/voxcpm1.5-0.5b-distill/k12_single_v1/final/`。第二阶段保留在 `dit-qat-distill/runs/<运行名>/{best,final}/`。新训练的 manifest 用 `model_variant`、`teacher_variant`、`ckpt_sha256` 和 `layout` 记录学生来源、教师来源、教师摘要和训练布局。开环 NPZ 的 `checkpoint_sha256` 指向实际回放检查点。更换录制后按[导出说明](../model-export/README.md#cfg-单分支-dit-开环参考)逐个更新。

GGUF 的 `voxcpm_dit_config_use_distill` 表示是否启用单分支和四个 `cfg_mlp` 张量。CFG 和 CFG-QAT 均为真。推理脚本优先检查本地 GGUF，部署时同步同一文件，并核对[影子配置](shadow-weights.md)。

## 从旧目录迁移

在仓库根目录运行 `bash scripts/migrate_model_paths.sh`。脚本只处理本地已存在的旧文件，改名后留下相对符号链接。重复执行会跳过同一文件，目标冲突时停止。旧目录仍有本地训练记录时，脚本只迁移 `runs/`，不创建目录链接。在新目录用 `uv sync` 创建环境。外部检查点、LMDB、板端文件和历史日志均保持原样。

| 旧路径或文件名片段 | 新路径或片段 |
|---|---|
| `dit-qat/` | `dit-qat-distill/`，保留 Python 包名 `dit_qat` |
| `assets/weights-distill/` | `assets/weights/cfg/k12_single_v1/` |
| `assets/qat/<实验名>/` 的权重和参考 | 分别迁入上表 CFG-QAT 两个目录 |
| `assets/mock/dit_distill.npz` | 指向 CFG 默认参考的兼容链接 |
| `distill-unified-`、`distill-qat-`、`unified-` | `cfg-k12_single_v1-`、`cfg-qat-`、`official-` |
| `*-dit_fsq_lm10-f16-q4_0.gguf` | `*-dit_fsq_lm10.gguf`，其他保留 F16 分组同理 |

[默认文件名](../config/model-defaults.env)供导出、量化、推理和评测共用。[名称转换规则](../scripts/lib/model-paths.sh)同时用于迁移和缺少主机 GGUF 时的影子配置回退。`_info.json` 随同名 GGUF 改名。运行 `bash scripts/test_model_paths.sh` 可在临时目录核对迁移、回退和上表名称。

旧设备尚未同步时可显式传入旧文件名。新部署用新名称同步，换板或重建后先复验 L4。
