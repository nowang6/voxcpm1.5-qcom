# VoxCPM1.5 推理测试

在主机 `inference/` 目录执行。测试名与标签见 [CMakeLists.txt](CMakeLists.txt)。日常测试使用合成夹具，真实权重、同源录制和设备内核分别验证。

## 日常回归

```bash
cmake -S . -B build-host -DCMAKE_BUILD_TYPE=Release -DVOXCPM_BUILD_TESTS=ON
cmake --build build-host -j"$(nproc)"
ctest --test-dir build-host -L '^(unit|graph)$' --no-tests=error --output-on-failure
```

当前共 25 项。用 `ctest --test-dir build-host -N` 查看本次构建注册的用例。

| 标签 | 测试 | 检查内容 |
|---|---|---|
| unit | `tts-cli`、`qc-env`、`seq-qc`、`dit-qc` | 参数、模型精度与影子选择，含 21 个 Q8_0 槽位 |
| unit | `dit-row-split`、`ar-control` | 分配边界和均分回退，生成上限与停止条件 |
| unit | `prompt-feat`、`vae-stream-layout`、`vae-pipeline`、`timestretch` | 参考特征布局、历史帧、尾包、队列与变速 |
| unit | `tokenizer`、`model-config`、`weight-store`、`io-utils` | 分词、采样率和步长、权重加载、输入输出与异常处理 |
| graph | `backend`、`kv-cache`、`fsq`、`cfm` | 图内存复用、缓存写入、量化边界、Euler 与 CFG |
| graph | `f16-qo`、`dit-matmul9` | F16 投影、九列矩阵乘与 ggml 回退 |
| graph | `prefill-audio-only`、`repack-only`、`prefill-matmul`、`vae-repack`、`vae-stream-kernel` | [P0 优化路径](README.md#prefill-和-audiovae-实验开关)与参考实现对照 |

## 真实模型与音频

准备[候选模型、分词器、参考音色和转写](README.md#准备输入)。启用集成测试后，CTest 注册 [pcm-sink](tests/pcm_sink_integration_test.sh)。脚本默认使用 FP16，下面显式选择部署示例的候选，检查串行与并行解码、回调取消和异常、PCM 与 WAV 一致性及尾包采样数。

```bash
cmake -S . -B build-host -DCMAKE_BUILD_TYPE=Release \
  -DVOXCPM_BUILD_TESTS=ON -DVOXCPM_BUILD_INTEGRATION_TESTS=ON
cmake --build build-host --target pcm-sink-test vae-stream-kernel-test -j"$(nproc)"
model="$PWD/../models/voxcpm1.5-0.5b-distill-unified-dit_fsq_lm10-f16-q4_0.gguf"
PCM_TEST_MODEL="$model" ctest --test-dir build-host -L '^integration$' --no-tests=error --output-on-failure
VOXCPM_PREFILL_QC=off VOXCPM_LM_QC=off VOXCPM_DIT_QC=off \
  ./build-host/examples/vae-stream-kernel-test "$model"
```

最后一条命令使用固定 latent，逐位比较每批 1、2、3、5 个 patch 的拼接音频，并在对应边界核对 21 处流式状态。完整输出为 7 × 7056 = 49,392 个采样点。

## 数值与设备验收

- 修改推理后使用同批完整录制执行[主机 L2、L4](README.md#主机对拍)。主机 CTest 不覆盖设备指令集、真实影子派生和完整生成。
- 换板、重建或更改配置后复验 [QCS8550](README.md#qcs8550-部署与合成) 或 [SM6650](README.md#sm6650-部署与合成)。设备测试须单独启动。
- 修改 DiT 后做[同源全帧回放和内核等价性检查](../docs/quantization-qa.md#67-蒸馏-dit-专项验收)。浮点门槛变更须记录[校准依据](../docs/quantization-qa.md#65-门槛变更规则)。
