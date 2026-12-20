# VoxCPM1.5 蒸馏模型 FP16 分组实验（2026-12-20）

**建议优先验证 1,103.76 MiB 的 10 层候选。** 它与 1,264.07 MiB 的 22 层候选均通过严格 L0、L1 全部 15 项、单步辅验与主机 L2。10 层版本少 160.31 MiB，22 层版本在 127 步中出现的 FSQ 格点变化更少。原始模型、默认量化规则和[验收门槛](quantization-qa.md#61-l1-真实输入主验收)未变。

选层和复验使用同一批录制，存在过拟合风险。未运行 L4、多文本和多音色评测、设备精度或速度测试。端侧复验前先关闭 DiT、Prefill 和 LM 影子，避免 FP16 矩阵被再次量化。

## 1. DiT 全 FP16

以[原始复验](#5-原量化版超差复验)的同源 FP16 为输入，恢复 DiT 第 1～7 层的 21 个 SwiGLU 矩阵。模型从 890.95 增至 969.70 MiB。DiT 全部 91 个张量与 FP16 一致，其他 492 个张量与原量化版逐字节一致。主机 CPU 3 线程关闭影子，每帧复位 mu、cond 和 x0，蒸馏求解 10 步。

| C++ 开环 | 128 帧平均 cos | 最低 cos | 索引 13 | 索引 67 |
|---|---:|---:|---:|---:|
| 原量化版 | 0.997378098 | 0.708260596 | 0.708260596 | 0.967469037 |
| 仅 DiT 恢复 FP16 | 0.999999910 | 0.999993086 | 0.999999642 | 0.999993086 |
| DiT、FSQ 和选定的 10 层恢复 FP16 | 0.999999910 | 0.999993086 | 0.999999642 | 0.999993086 |

两份新回放 CSV 与整模型 FP16 逐字节一致。三份主要产物均通过同源检查，128 帧蒸馏参考复算最大绝对误差为 0。开环不含 LM 反馈与 VAE，无法单独证明音质。

## 2. LM 和 FSQ 敏感度

所有方案均保留 DiT 为 FP16。数字为从 0 开始的 Base LM 层号，每层恢复 4 个注意力矩阵和 3 个 MLP 矩阵。FSQ 恢复输入、输出投影，`enc-proj` 恢复 `enc_to_lm_proj.weight`。格点变化在 `fsq_layer.out_proj` 输入处与 FP16 比较，分别统计预填末位和首步，各 256 个潜变量。两列相对误差上限为 1.91% 和 2.05%，Pearson 下限为 0.999 和 0.998。

| DiT 之外的 FP16 组 | MiB | 格点变化 末位 / 首步 | lm_hidden | seam_fsq | L1 超差项 | L2 |
|---|---:|---:|---:|---:|---|---|
| 无 | 969.70 | 4 / 13 | 2.82% | 3.71% | lm_hidden, seam_fsq | 失败 |
| FSQ | 970.17 | 7 / 14 | 2.75% | 2.64% | lm_hidden, seam_fsq, seam_mu | 失败 |
| enc-proj | 970.64 | 5 / 13 | 3.19% | 2.96% | lm_hidden, seam_fsq | 通过 |
| FSQ、enc-proj | 971.10 | 8 / 14 | 3.14% | 2.74% | lm_hidden, seam_fsq | 失败 |
| 22 | 983.06 | 6 / 14 | 2.86% | 3.22% | lm_hidden, seam_fsq | 失败 |
| 23 | 983.06 | 5 / 9 | 2.70% | 2.00% | lm_hidden, seam_mu | 失败 |
| FSQ、23 | 983.53 | 6 / 7 | 2.92% | 1.88% | lm_hidden | 失败 |
| enc-proj、23 | 983.99 | 5 / 7 | 2.88% | 2.02% | lm_hidden | 通过 |
| FSQ、enc-proj、23 | 984.46 | 6 / 6 | 3.24% | 2.08% | lm_hidden, seam_fsq, seam_stop | 通过 |
| 22、23 | 996.42 | 6 / 9 | 3.06% | 2.25% | lm_hidden, seam_fsq | 通过 |
| FSQ、22、23 | 996.89 | 6 / 7 | 2.92% | 1.88% | lm_hidden | 失败 |
| enc-proj、22、23 | 997.35 | 6 / 7 | 3.36% | 2.02% | lm_hidden | 通过 |
| FSQ、enc-proj、22、23 | 997.82 | 6 / 6 | 3.24% | 2.08% | lm_hidden, seam_fsq, seam_stop | 通过 |
| FSQ、选定的 10 层 | 1103.76 | 2 / 4 | 1.74% | 1.54% | 通过 | 通过 |
| FSQ、2～23 | 1264.07 | 2 / 3 | 1.72% | 1.35% | 通过 | 通过 |

仅恢复末一两层或投影的方案均未同时通过 L1、L2。随后扩展到连续尾层，搭配 FSQ 时首先通过的连续尾段为 2～23。以此为起点，每轮尝试将其中一层改回 Q8_0。CUDA FP32 初筛先按 L1 中间量和首步门槛排除超差组合，再优先减少两处格点变化总数，平局时比较最差相对误差占用率。依次移除 4、5、22、11、17、12、14、15、10、2、8、6。剩余 10 层中再单独移除任一层都未过初筛。此搜索未证明全局最优。

选定的 10 层为 **3、7、9、13、16、18、19、20、21、23**。最后用真实 GGUF 运行 CPU 严格验收，包括双 KV。相对原量化版只改变 93 个矩阵，编码器输出投影保持 Q8_0。583 个张量中有 16 个 Q4_0、220 个 Q8_0 和 347 个 F16。L1 的 `lm_hidden` 和 `seam_fsq` Pearson 为 0.99983 和 0.99948。独立 L2 的 `lm_hidden` 最大绝对误差 0.02995、Pearson 0.998790，`residual_hidden` 为 0.09127 和 0.999656。

## 3. 录制输入的 127 步辅助检查

[诊断脚本](../quantization/validate_fsq_steps.py)使用 RTX 5060 Ti 和 PyTorch FP32。先执行各自预填，再固定同批 `lm_steps.npz` 的 `pred_feat` 输入，分别计算 FeatEncoder、双 LM、FSQ 和投影，逐步更新 KV。录制共 128 个 patch，末帧停止后没有下一次更新。下表对比同源 FP16 的 127 × 256 个潜变量及送入 DiT 的 mu。该项仅作诊断，L1 仍以 `prefill.npz` 为准。

| DiT 之外的 FP16 组 | 格点变化 / 32,512 | 单步最多变化 | mu 平均 cos | mu 最低 cos |
|---|---:|---:|---:|---:|
| 无 | 999 | 32 | 0.99987159 | 0.99956238 |
| FSQ、选定的 10 层 | 461 | 25 | 0.99991045 | 0.99963105 |
| FSQ、2～23 | 287 | 16 | 0.99992325 | 0.99977802 |
| FSQ | 869 | 29 | 0.99988258 | 0.99959848 |
| enc-proj | 988 | 26 | 0.99989135 | 0.99962054 |
| 23 | 761 | 34 | 0.99988859 | 0.99952228 |
| 22、23 | 768 | 30 | 0.99988795 | 0.99957563 |

## 4. 复现

在根目录使用 Bash。`--keep-f16` 仅用于 Q4_0 基础策略。分组写入 `quantize.keep_f16`，L0 与 L1 校验具体矩阵类型和直方图。原参数重新量化与原 GGUF 逐字节一致。下面的命令将结果写入单独目录。

```bash
source model-export/.venv/bin/activate
cmake -S quantization -B quantization/build -DCMAKE_BUILD_TYPE=Release -DGGML_OPENMP=OFF
cmake --build quantization/build --target quantize -j6
cmake -S inference -B inference/build-review-15 -DCMAKE_BUILD_TYPE=Release
cmake --build inference/build-review-15 --target voxcpm-prefill-forward voxcpm-dit-replay -j6
export FP16_GGUF="$PWD/models/voxcpm1.5-0.5b-distill-unified-fp16.gguf"
export PREFILL_BIN="$PWD/inference/build-review-15/examples/voxcpm-prefill-forward"
export VOXCPM_DIT_QC=off VOXCPM_PREFILL_QC=off VOXCPM_LM_QC=off OMP_NUM_THREADS=6
out=$(mktemp -d "$PWD/models/precision.XXXXXXXX")
for variant in dit lm10 lm22; do
    case "$variant" in
        dit)  keep=dit ;;
        lm10) keep=dit,fsq,base-3,base-7,base-9,base-13,base-16,base-18,base-19,base-20,base-21,base-23 ;;
        lm22) keep="dit,fsq,$(seq -s , -f 'base-%g' 2 23)" ;;
    esac
    quantization/build/quantize --threads 8 --input "$FP16_GGUF" --keep-f16 "$keep" --output "$out/$variant.gguf"
    OMP_NUM_THREADS=3 inference/build-review-15/examples/voxcpm-dit-replay "$out/$variant.gguf" assets/mock/dit_distill.npz >"$out/$variant.csv"
done
for variant in lm10 lm22; do
    SKIP_L2=1 bash quantization/run_qa.sh "$out/$variant.gguf"
    (cd inference && OMP_NUM_THREADS=3 "$PREFILL_BIN" --threads 3 --model "$out/$variant.gguf")
done
python quantization/validate_fsq_steps.py --device cuda --fp16 "$FP16_GGUF" --gguf "$out"/{dit,lm10,lm22}.gguf
```

仅恢复 DiT 的版本在 L1 返回 1。其他实验可替换 `keep` 复现。L1 超差时脚本会提前退出，表中各版本均独立执行 L2。原 FP16、量化版及夹具摘要见[原始记录](#5-原量化版超差复验)。本轮主要产物的 SHA256 如下。

```text
d63cda30dba036ff7c43295f88ee4f25853b604e91552cef39bf69e94e5b70ef  models/voxcpm1.5-0.5b-distill-unified-dit-f16-q4_0.gguf
5131b33082726554c053c2ceda5bbca95658c84e3ad5021df6158c184a61f1bb  models/voxcpm1.5-0.5b-distill-unified-dit_fsq_lm10-f16-q4_0.gguf
84873ab28dcd86fb6163a293689695d3581ca7c97c1138bd617fe24d254ee377  models/voxcpm1.5-0.5b-distill-unified-dit_fsq_base-2-23-f16-q4_0.gguf
```

## 5. 原量化版超差复验

默认量化版 L0 通过，L1 严格模式通过 13/15 项并返回 1。按[架构 D9](architecture.md#8-设计决策记录)和 [QA §6.5](quantization-qa.md#65-门槛变更规则)保留原相对门槛与 Pearson 下限。先前按本候选实测值乘 1.4 得到的门槛缺乏独立基准，已撤回。两项绝对误差仍低于历史绝对上限 0.030、0.040，但参考幅值已从 1.570、1.947 降到 0.4927、0.8814，历史上限不能单独证明新模型可用。

Linux x86_64，torch 2.15.0+cu132，CPU 前向，6 线程。主验收使用 seed 20260920 的 `prefill.npz`（T=141，文本 119，音频 22）与 seed 1234 的首步衔接。FP16 自对照 15 项误差全零。折算绝对上限按表中参考幅值乘相对上限计算，实际脚本用未舍入值并保留 10% 护栏。

| 项目 | FP16 幅值 | 相对上限 | 折算绝对上限 | 最大绝对误差 | 相对误差 | Pearson 实测 / 下限 | 结果 |
|---|---:|---:|---:|---:|---:|---:|---|
| `feat_embed` | 3.822e+00 | 4.90e-03 | 0.01873 | 7.221e-03 | 1.89e-03 | 0.99997 / 0.9999 | OK |
| `combined_embed` | 3.822e+00 | 4.90e-03 | 0.01873 | 7.221e-03 | 1.89e-03 | 0.99997 / 0.9999 | OK |
| `enc_outputs_raw` | 8.986e+01 | 1.54e-02 | 1.384 | 1.462e-01 | 1.63e-03 | 0.99999 / 0.9998 | OK |
| `enc_outputs` | 8.986e+01 | 1.54e-02 | 1.384 | 1.462e-01 | 1.63e-03 | 0.99999 / 0.9998 | OK |
| `lm_hidden` | 4.927e-01 | 1.91e-02 | 0.009411 | 1.390e-02 | 2.82e-02 | 0.99969 / 0.9990 | FAIL |
| `residual_inputs` | 8.986e+01 | 1.54e-02 | 1.384 | 1.462e-01 | 1.63e-03 | 0.99999 / 0.9998 | OK |
| `residual_outputs` | 3.003e+01 | 6.40e-03 | 0.1922 | 1.163e-01 | 3.87e-03 | 0.99998 / 0.9998 | OK |
| `residual_hidden` | 1.822e+01 | 3.70e-03 | 0.06741 | 4.332e-02 | 2.38e-03 | 0.99993 / 0.9998 | OK |
| `base_kv` | 1.364e+01 | 1.05e-02 | 0.1432 | 1.015e-01 | 7.45e-03 | — / — | OK |
| `res_kv` | 1.908e+01 | 1.60e-02 | 0.3053 | 1.348e-01 | 7.07e-03 | — / — | OK |
| `seam_raw` | 2.185e+01 | 1.37e-02 | 0.2993 | 2.931e-02 | 1.34e-03 | 0.99996 / 0.9980 | OK |
| `seam_fsq` | 8.814e-01 | 2.05e-02 | 0.01807 | 3.271e-02 | 3.71e-02 | 0.99790 / 0.9980 | FAIL |
| `seam_stop` | 8.347e+00 | 2.54e-02 | 0.212 | 1.707e-02 | 2.05e-03 | 1.00000 / 0.9980 | OK |
| `seam_res` | 9.689e+00 | 1.17e-02 | 0.1134 | 5.056e-02 | 5.22e-03 | 0.99996 / 0.9980 | OK |
| `seam_mu` | 3.113e+00 | 1.02e-02 | 0.03175 | 2.976e-02 | 9.56e-03 | 0.99992 / 0.9980 | OK |

主机 L2 对照同批原仓录制，CPU 3 线程，关闭影子。FP16 和原量化版均返回 1，双 KV 与单步衔接通过。FP16 也有超差，须分开排查实现与量化误差。

| 模型 | L2 超差项 | 最大绝对误差 / 上限 | Pearson / 下限 |
|---|---|---:|---:|
| FP16 | feat_encoder_out | 0.07533 / 0.075 | 0.999991 / 0.9995 |
| 原量化版 | lm_hidden | 0.04690 / 0.043 | 0.997490 / 0.9980 |
| 原量化版 | residual_hidden | 0.1484 / 0.15 | 0.999288 / 0.9994 |

沿用 §4 的环境变量，分别运行下列命令。严格模式在 L1 停止，诊断模式继续执行辅验。

```bash
SKIP_L2=1 bash quantization/run_qa.sh
SKIP_L2=1 bash quantization/run_qa.sh --report-only
cd inference
for model in ../models/voxcpm1.5-0.5b-distill-unified-{fp16,q4_0}.gguf; do
    OMP_NUM_THREADS=3 "$PREFILL_BIN" --threads 3 --model "$model"
    OMP_NUM_THREADS=3 ./build-review-15/examples/voxcpm-dit-replay "$model" ../assets/mock/dit_distill.npz
done
```

原产物和夹具的 SHA256 如下。

```text
e0ccb97824b8e81c9aa6479cd4d5fffb30ce24d7dbbe856b5c99835491f740d1  assets/mock/prefill.npz
83edd67eb6712cb04390b08ce69fc9156a0068b0f92574758a904bc349bbb791  assets/mock/lm_init.npz
37ed1bcd2672f739a48d49f895bb155b6a3b65e2b857ff4c7db2a2abd35cbf6b  assets/mock/lm_steps.npz
89f594add11152151c05280b51d9a61ccd7db1f0bd970c53691badea42f5d9ef  assets/mock/reference.wav
2f86f885ceb6ddec2918aebfa1e5eed3a5d151a5a21e0b42f291d74665fd7828  assets/mock/dit_distill.npz
be7eaff41a40445d2967d32544237626a1c15ab7dd41b15be84bccf5a397fbc8  models/voxcpm1.5-0.5b-distill-unified-fp16.gguf
f60cde8b044f2ed3d84706b381a74aa54ddfbdb9b2e0ed4a4bb8ae5f0cc99e49  models/voxcpm1.5-0.5b-distill-unified-q4_0.gguf
```
