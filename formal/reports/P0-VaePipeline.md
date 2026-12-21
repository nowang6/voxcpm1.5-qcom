# P0 · VaePipeline 检查报告

## 版本

- 工程提交：`e38b8cf`，工作区含未提交的 `formal/` 实现与其它迁移改动。
- 规格：`tla/p0/VaePipeline.tla`、`tla/common/Common.tla`。
- TLC：`TLC2 Version 2026.12.16.022133 (rev: 7c00e6c)`，tla2tools 1.8.0。
- 运行：`formal/out/full-20261221/`，命令 `bash formal/scripts/run_all.sh --jobs 4 --run full-20261221`。

## 复现

模块 `tla/p0/VaePipeline.tla`。配置见 `tla/p0/configs/P0_*.cfg`。每个配置先跑性质遍（去掉 `Reach_*`），再跑可达遍。矩阵运行保留死锁检测，并加 `-continue`。

## 边界

- 单生产者、单消费者；允许独立取消与顺序重复 finish。无并发析构。
- 锁与条件变量按 wait/notify/acquire 分步建模；虚假唤醒由 `SpuriousWakeup` 门控。
- Normal 配置 `TaskCount=5`，`MaxWaitIdleCalls=0`、`MaxCheckCalls=0`，把 wait_idle 放到专用配置，避免状态爆炸。WaitIdle 配置 `TaskCount=4` 且调用 1 次。
- 空任务配置不列出 VL02：全称量词空集时 TLC 把该式当成重言式报错。
- 活性依赖弱公平与锁竞争无永久饥饿。取消与故障是可选环境事件。

## 搜索

23 个基线配置全部 `complete`。最大一例为 `P0_WaitIdle_cancel_cap2`：生成 7028、不同 4008、深度 57、约 3 s。无死锁、无超时。

## 结果

V01～V13 与所列 VL 在全部基线配置上成立。各配置列出的 `Reach_*` 均在可达遍命中，包括阻塞提交、反压唤醒、空队列睡眠、取消、消费/收尾故障、wait_idle 三类返回、重复 finish 与排空。

## 反例

基线无反例。错误变体见 [Mutations.md](Mutations.md)。

## 实现对照

对照 `inference/tts/vae_pipeline.cpp` 与 `inference/tests/vae_pipeline_test.cpp`。

| 测试场景 | 模型配置 | 结论 |
|---|---|---|
| 顺序所有权、容量 1/2、1000 次提交后 finish | Normal / Backpressure | 通过 |
| 满队列反压，取消或消费失败唤醒阻塞提交 | Cancel / ConsumeError | 通过 |
| 空队列取消后 finish 抛错且不调用收尾 | EmptyCancel | 通过 |
| wait_idle 在完成、取消、失败时返回 | WaitIdle_* | 通过 |
| 收尾回调抛错并传播 | FinishError / EmptyFinishError | 通过 |
| 空输入重复 finish 只收尾一次 | Empty / RepeatedFinish | 通过 |

实现差异（不构成基线失败）：

- `finish()` 用 `closed_` 与 `worker_.joinable()` 保证幂等，没有单独的 finish 计数成员。
- 异常路径不清零 `busy_`；模型同样允许异常退出时 busy 仍为真。
- `check_locked()` 先抛原始异常再抛取消，对应 V10。
- `break` 到 `finish_()` 之间若发生取消，已获准的收尾仍可能执行；设计允许该窗口。
- `wait_idle` 在队列空且不忙时即可返回，不覆盖收尾回调是否结束。
