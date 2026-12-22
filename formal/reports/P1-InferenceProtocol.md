# P1 · InferenceProtocol 检查报告

2026-12-22 在主机使用 TLC 1.8.0 复验。运行 `bash formal/scripts/run_all.sh --jobs 4`，本次输出目录为 `formal/out/tail-fix-095152/`。

## 尾块交接

[当前实现](../docs/implementation-mapping.md)在循环内只提交非尾整块。完整尾块和不足一块的尾块都由循环出口的 vae_flush 提交。基线采用 `DeferTail=TRUE`、`HandoffExplicit=FALSE`，消费者拿到尾块即可借池。I01～I10 和 IL01～IL03 均通过。Reach_MaxTail 和 Reach_Borrow 均命中，M=6 时还覆盖了 stop 后借池。

## 搜索

| 配置 | 场景 | 生成 | 不同 | 深度 | 耗时 s |
|---|---|---:|---:|---:|---:|
| IP_baseline_M1-4 | 出口提交 | 3361 | 2343 | 71 | 3 |
| IP_control_M1-4 | 提前入队，消费者等待交接 | 3801 | 2563 | 71 | 3 |
| IP_noborrow_M1-4 | 禁用借池 | 3193 | 2217 | 70 | 3 |
| IP_decodefail_M1-4 | 出口提交，注入解码失败 | 5896 | 3909 | 72 | 4 |
| TailHandoff_M3_cap1 | 上限 3，队列容量 1 | 1240 | 1028 | 54 | 1 |
| TailHandoff_M3_cap2 | 上限 3，队列容量 2 | 1240 | 1028 | 54 | 2 |
| TailHandoff_M6_cap1 | 上限 6，队列容量 1 | 10483 | 6617 | 97 | 3 |
| TailHandoff_M6_cap2 | 上限 6，队列容量 2 | 10798 | 6752 | 97 | 3 |

以上配置均完整结束，所列可达目标全部命中。解码失败时覆盖了解绑、异常传播和资源回收。

## 修复前反例与回归检查

修复前的基线生成 5637 个状态，其中 3687 个不同，违反 I01、I02。M16 保留 `DeferTail=FALSE`、`HandoffExplicit=FALSE`，仍能复现两项违反。

- [I02 轨迹](traces/M16-I02.txt)中，最大生成长度和最小停止长度均为 3。第 3 个 patch 填满尾块时，AR 尚未完成计算，VAE 已借池。
- [I01 轨迹](traces/IP_baseline-I01.txt)中，VAE 仍绑定线程池，AR 开始执行 FeatEncoder，两个使用者同时出现在 arPoolUsers 中。

## 验证范围

组合模型抽象了流水线内部锁和 ggml 工作线程，只验证有限参数下的调度。另在 x86 主机用临时 tts-bin 启用 Android 三线程配置，确认并行路径实际借池。固定 seed 42、关闭变速、限制生成 3、6、4 个 patch，三组克隆合成的 WAV 分别与串行结果逐字节一致。尚未在设备上复验。
