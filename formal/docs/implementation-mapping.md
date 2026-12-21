# 规格与实现映射

依据[推理运行时约束](../../docs/architecture.md)建立以下对照。实现变更时按函数和事件核对[性质目录](properties.md)。

| 规格与编号 | 实现入口 | 对照事件 |
|---|---|---|
| VaePipeline · V01～V13、VL01～VL07 | [接口](../../inference/tts/vae_pipeline.h)、[执行逻辑](../../inference/tts/vae_pipeline.cpp) | submit 入队、run 取队首、锁外 consume、清忙、wait_idle、cancel、finish、check_locked、析构回收 |
| P0 场景 | [现有流水线测试](../../inference/tests/vae_pipeline_test.cpp) | 输入所有权、反压、重复 finish、异常传播、空闲屏障 |
| ArenaLifecycle · A01～A12 | [后端](../../inference/src/backend.cpp)、[引擎](../../inference/tts/tts_engine.cpp) | build_ar_graphs 与 run_ar_loop 中各图的 tensor_set、compute、tensor_get |
| KVCache · K01～K14 | [Prefill](../../inference/src/prefill.cpp)、[注意力图](../../inference/src/models/llama-graph.cpp) | 持久缓存初始化、序列 cpy、单步 set_rows、依赖写入结果的 view 和前缀 mask |
| ARLoop · R01～R17 | [引擎](../../inference/tts/tts_engine.cpp) | run_ar_loop、submit_vae_block、vae_flush、consume_vae_task |
| InferenceProtocol · I01～I10、IL01～IL03 | [引擎](../../inference/tts/tts_engine.cpp)、[工作线程](../../inference/tts/vae_pipeline.cpp) | 借池、解绑、finish_audio、异常路径先销毁流水线再释放变速器 |

## 待验证风险：完整尾块借用 AR 线程池

当前完整块在 stop 分支之前提交。达到上限或已预告 stop 都会设置 tail。并行 VAE 开启、ar_threads 为正且存在 AR 线程池时，工作线程可为尾块绑定该池。仅达到上限时，生产者仍会执行本轮 FeatEncoder、BaseLM 和 ResidualLM。

最小候选场景取 N=M=3，上一轮 stop 为 0。下图是待检查的调度。2026-12-21 的 TLC 在基线模型上给出 I01/I02 反例，见 [InferenceProtocol 报告](../reports/P1-InferenceProtocol.md)；尚无设备复现。

```mermaid
sequenceDiagram
    participant AR as AR 线程
    participant V as VAE 工作线程
    participant P as AR 线程池
    AR->>V: 提交第 0～2 个 patch，tail=true
    V->>P: 绑定并开始尾块解码
    AR->>P: 仅达上限，仍进入 FeatEncoder
    Note over AR,P: 检查计算区间是否重叠
    V->>P: 解绑并恢复线程设置
```

分别记录绑定区间、实际计算区间和最后一次 AR 使用事件。I01 检查独占前提下的实际重叠，I02 检查借用时是否已完成交接。还需核实后端对同一线程池并发调用的契约。即使交接规则被违反，也不能单凭模型推断设备已发生故障。

对照场景包括同一轮命中 stop、上限为 4 时退出循环后才刷新不完整块，以及未配置借池。解码抛错时单独检查解绑、恢复线程数、传播原始异常与回收资源的顺序。
