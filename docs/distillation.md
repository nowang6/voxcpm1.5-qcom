# VoxCPM1.5 两阶段蒸馏

第一阶段减少每步 DiT 的分支数，第二阶段让低精度 DiT 尽量复现第一阶段的输出。两阶段都保留 8 层 DiT、每个 patch 4 帧和 10 步 Euler 求解。

```text
官方双分支 DiT
  └─ 第一阶段 CFG 蒸馏 → 单分支 CFG 学生 k12_single_v1/final
                          ├─ 直接导出和离线量化 → CFG-PTQ 对照
                          └─ 冻结为教师，初始化同结构学生
                              └─ 第二阶段 DiT 量化感知蒸馏
                                  └─ 导出和离线量化 → CFG-QAT 候选
```

## 第一阶段 · CFG 蒸馏

在 [cfg-distill](../cfg-distill/README.md) 中冻结官方教师，训练学生用一次前向预测教师有条件、无条件两路合成的速度场。每步从 2 × 9 行降为 9 行。学生增加零初始化的 `cfg_mlp`，训练和推理都使用 `w = 2.0`，关闭 dt 嵌入。

当前学生是 K12 单音色的 `k12_single_v1/final`。训练复现时先核对[首步 loss](../cfg-distill/README.md#首步-loss-基准)。该检查点作为冻结的 QAT 教师。默认部署使用第二阶段 QAT 学生 `P-full/final` 和 GPTQ149-A12 上游。直接量化的 CFG-PTQ 原版 A12 保留为回退。

## 第二阶段 · DiT 量化感知蒸馏

在 [dit-qat-distill](../dit-qat-distill/README.md) 中，教师和学生都从第一阶段同一份 91 张量检查点初始化。加载时将 BF16 权重转为 FP32，教师冻结，学生在指定矩阵上模拟 ggml 量化。两者均为单分支。

- [单步损失 Lv](../dit-qat-distill/dit_qat/losses.py) 在相同输入上比较速度场。可选的轨迹损失 Ltraj 从教师状态起步，比较学生连续求解的轨迹。
- [布局表](../config/dit_layouts.json) 指定量化哪些矩阵。当前 P 配方只对第 1～7 层的 21 个 SwiGLU 矩阵做权重伪量化，固定块尺度，学习率为 `1e-7`，用 `--select_path alt` 按含激活量化的路径选模。实验依据见 [W8A8 方案 §6](../dit-qat-distill/docs/qat-w8a8-plan.md)。
- 学生导出为 91 键 FP32 主权重。按[实验检查点流程](../model-export/README.md#实验检查点)生成 FP16 GGUF，再用量化器实现目标布局。P-full 已完成 28,620 步训练，常规部署和性能预设共用 P-full + A12。客观质量评分仍待实测。

## 交接和验收

两个训练工程各用自己的 uv 环境。第二阶段复用第一阶段的模型定义、VoxCPM1.5 LMDB 和学生权重。数据根目录为 `/data/datasets/cfg-distill/voxcpm1.5/`。禁止混用旧版 4 层、2 帧数据。

| 要回答的问题 | 对照方法 |
|---|---|
| CFG 蒸馏后是否保留朗读质量 | 官方与 CFG 学生用相同文本、音色和推理参数做[语音评测](../eval/README.md) |
| QAT 训练是否有效 | 固定非 DiT 权重、DiT 布局和输入，对照同布局 PTQ 与 QAT 相对冻结 CFG 教师的误差 |
| 导出和执行是否正确 | 每个候选与自身检查点做单步、轨迹和[同源开环](quantization-qa.md#41-cfg-单分支-dit-开环对拍)，复核 GGUF 类型和字节 |
| 能否部署 | 按[量化 QA](quantization-qa.md)和[推理说明](../inference/README.md)执行 L0～L4，使用相同影子配置测质量与 RTF |

`dit_fsq_mat19_gptq149_a12` 保留 DiT 全 F16，P-full + A12 使用 P 布局。两者直接比较会同时改变训练来源和 DiT 精度。路径、来源和实验名见[模型变体](model-variants.md)。
