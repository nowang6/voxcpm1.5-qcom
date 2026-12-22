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

## 完整尾块借用 AR 线程池

[ggml_graph_compute](../../inference/third_party/ggml/src/ggml-cpu/ggml-cpu.c) 复用线程池时直接改写同一份 cgraph、cplan 和 current_chunk，调用线程也会使用 workers[0]。两个后端不能同时在该池上执行图。

修复前，N=M=3 且未命中 stop 时，生产者在执行最后一次 FeatEncoder、BaseLM 和 ResidualLM 之前就提交满尾块。并行 VAE 借池时可能与这些计算重叠。M16 保留了这条路径。

[plan_block](../../inference/tts/ar_control.h) 现在只允许非尾整块在循环内提交。达到上限或预告停止时，尾块留在 pending，直到 [run_ar_loop](../../inference/tts/tts_engine.cpp) 退出循环后由 vae_flush 提交。命中 stop 时跳过 LM，单纯达到上限时保留最后一次 LM 更新。两条路径都先完成 AR 计算，再通过队列交付尾块。解码抛错时仍先解绑并恢复线程数。

在 InferenceProtocol 中，DeferTail 表示生产者延迟入队，HandoffExplicit 表示消费者额外等待。当前基线仅开启前者。I01 检查线程池互斥，I02 检查借池时 AR 已完成计算。详见[检查报告](../reports/P1-InferenceProtocol.md)。
