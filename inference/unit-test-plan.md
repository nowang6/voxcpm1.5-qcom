# VoxCPM1.5 推理测试

在主机 `inference/` 目录执行。测试名与标签见 [CMakeLists.txt](CMakeLists.txt)。日常测试使用合成夹具，真实权重、同源录制和设备内核分别验证。

## 日常回归

运行 [run_tests.sh](run_tests.sh) 会配置并增量构建主机 Release 版本，然后按标签运行 CTest。

```bash
./run_tests.sh                 # unit + graph，27 项
./run_tests.sh --integration   # 只跑真实资产测试，3 项
./run_tests.sh --all           # 全部 30 项
```

x86_64 Linux 上安装 AArch64 交叉工具链和 QEMU 用户态模拟器（`qemu-aarch64` 或 `qemu-aarch64-static`）后，默认和 `--all` 还会执行 [ARM lane 回归](tests/vae_lane_arm_test.sh)。该测试在独立目录交叉构建并用 QEMU 运行真实 SDOT，须命中 `lane=1` 并与 ggml 逐位一致。缺少工具时明确报告跳过，原生 x86 只验证 lane 布局。单独执行 `bash tests/vae_lane_arm_test.sh` 时缺少依赖会失败。QCS8550 的 full 和流式对照仍须实测。SM6650（NDK 构建）已于 2026-12-22 在板上通过 full 形状的 `prefill-matmul-test`、`vae-repack-test` 以及 Lane 开、关两种设置的 `vae-stream-kernel-test`，见[SM6650 专项检查](README.md#sm6650-专项检查)。

默认模式关闭集成测试注册。用 `ctest --test-dir build-host -N` 查看本次构建注册的用例。

| 标签 | 测试 | 检查内容 |
|---|---|---|
| unit | `tts-cli`、`seq-qc`、`dit-qc` | 参数、模型精度与影子选择，含 21 个 Q8_0 槽位 |
| unit | `qc-env`、`qc-guard` | 在临时目录验证文件名回退、配置覆盖和模拟 ADB 的 L4 日志，不读取本机模型 |
| unit | `qcs-profiles` | 检查 12 个实验组合、常用别名、环境隔离、L4 拒绝路径、行分配和中位轮汇总 |
| unit | `dit-row-split`、`ar-control` | 分配边界和均分回退，生成上限与停止条件 |
| unit | `prompt-feat`、`vae-stream-layout`、`vae-pipeline`、`timestretch` | 参考特征布局、历史帧、尾包、队列与变速 |
| unit | `tokenizer`、`model-config`、`weight-store`、`io-utils` | 分词、采样率和步长、权重加载、输入输出与异常处理 |
| graph | `backend`、`kv-cache`、`fsq`、`cfm` | 图内存复用、缓存写入、量化边界、Euler 与 CFG |
| graph | `f16-qo`、`dit-matmul9` | F16 投影、九列矩阵乘与 ggml 回退。P1-C 增加四种 F16 形状、1～3 线程、四种输入的 48 组逐位对照，同时检查共享打包 |
| graph | `dit-matmul9` 的 P1-D 路径 | 有 I8MM 时用三个独立 REPACK 权重做 1～3 线程 × 四组输入的整层逐位比较，覆盖共享打包、SwiGLU 融合、尾列和非均分边界。普通权重、非九列、未开启精度保护时检查回退 |
| graph | `feat-matmul5` | FeatEncoder 四种投影、1～3 线程、零值与量化边界、共享打包、非连续和批量输入回退。ARM DotProd 上逐位比较 ggml，x86 检查回退 |
| graph | `prefill-audio-only`、`repack-only`、`prefill-matmul`、`vae-repack`、`vae-stream-kernel` | [P0 优化路径](README.md#prefill-和-audiovae-实验开关)与参考实现对照 |

## 真实模型与音频

准备[候选模型、分词器、参考音色和转写](README.md#准备输入)。音频测试默认使用 `pfull-a12`，三个影子开关全关。可用 `PCM_TEST_MODEL` 指定其他同版本 GGUF 的绝对路径。

- [pcm-sink](tests/pcm_sink_integration_test.sh) 固定生成 1、2、3、4、7 个 patch，逐次核对实际帧数和每个 patch 的 7056 个采样点。检查回调取消、异常和 PCM 与 WAV 一致性，并逐字节比较 7 个 patch 的串行与并行 WAV。
- [vae-stream-equivalence](tests/vae_stream_integration_test.sh) 使用固定 latent，逐位比较每批 1、2、3、5 个 patch 的拼接音频，并在对应边界核对 21 处流式状态。完整输出为 7 × 7056 = 49,392 个采样点。
- [qc-model](tests/qc_model_test.sh) 使用 `model-export/.venv` 读取 GGUF 元数据，检查别名识别与 QAT 重排限制。需要 `models/` 下的 `voxcpm1.5-0.5b-cfg-k12_single_v1-q4_0.gguf` 和 `voxcpm1.5-0.5b-cfg-qat-P-full-fsq_mat19_gptq149_a12.gguf`。缺少依赖时该项失败。

## 数值与设备验收

- 修改推理后使用同批完整录制执行[主机 L2、L4](README.md#主机对拍)。主机 CTest 不覆盖设备指令集、真实影子派生和完整生成。
- 换板、重建或更改配置后复验 [QCS8550](README.md#qcs8550-部署与合成) 或 [SM6650](README.md#sm6650-部署与合成)。设备测试须单独启动。
- 修改 DiT 后做[同源全帧回放和内核等价性检查](../docs/quantization-qa.md#67-cfg-单分支-dit-专项验收)。浮点门槛变更须记录[校准依据](../docs/quantization-qa.md#65-门槛变更规则)。

## 流式推理生命周期

`bash run_tests.sh --all` 在原有 1、2、3、4、7 个 patch 和 21 处状态测试上增加串并行 F32 全量比较。7 个 patch、每批 3 个 patch 的原速请求有三次写回，依次交付 3、3、1 个 patch。变速测试另核对 Sonic flush。详见 [双板流式推理验收](../docs/performance-and-acceptance.md#双板流式推理验收)。

`pcm-sink-test` 在同一进程中逐句创建并销毁 TtsEngine，每句重新加载、建图和清空 KV。各请求内部复用静态图。以下变量只供测试程序使用。

- `PCM_TEST_RECOVER=1` 用上述原速 7 个 patch 配方，依次注入首块取消、第三块取消、写回抛异常和结束回调抛异常，每次后接正常请求。检查回调次数及正常请求 F32 哈希。
- `PCM_TEST_REPEAT=30` 固定正常请求次数。`PCM_TEST_SECONDS=3600` 按单调时钟运行，到时完成当前句。`PCM_TEST_ALT_TEXT` 交替目标文本，各自比对首个成功请求。
- `--pcm-f32 /dev/null` 让测试消费者仅增量累计样本数和哈希。此时 PCM 路径参数标识纯流式模式，测试程序不写文件。需要检查实际输出文件时使用 tts-bin。
