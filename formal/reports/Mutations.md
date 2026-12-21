# 错误变体检查报告

运行：`formal/out/full-20261221/`。每个变体要求列出的 Reach 全部命中，且违反集合等于配置中的 `expect-violation`。16 个主变体均命中。

| 变体 | 预期 | 实际 | 可达 | 说明 |
|---|---|---|---|---|
| M01 | VL01 | VL01 | CancelWhileIdleSleep | 取消不通知。主配置先给出已阻塞生产者的 VL01 |
| M01_VL04 | VL04 | VL04 | 同上 | 补充：工作线程在空队列上永久睡眠。轨迹 [traces/M01-VL04.txt](traces/M01-VL04.txt) |
| M02 | V07 | V07 | WaitIdleOk | wait_idle 只看队空 |
| M03 | V07 | V07 | WaitIdleOk | 出队与置忙之间释放锁 |
| M04 | V09 VL01 VL02 | 相同 | Drained | 在途未完成即允许收尾，并连带活性失败 |
| M05 | V10 | V10 | ConsumeFault | 取消错误覆盖原始异常 |
| M06 | A04 | A04 | EarlyFill | 提前填入另一共享图 |
| M07 | A05 | A05 | SkipRead | 未读完输出就切换占用 |
| M08 | K11 | K11 | KVInPrefillArena | KV 放在 prefill arena |
| M09 | K02 K03 | K02 K03 | BaseRead | 写入位置偏移一格 |
| M10 | K05 | K05 | BaseRead | V 写完前读取 |
| M11 | K09 K10 | K09 K10 | RoundDone | 跳过 Residual 提交仍标记轮完成。设计原文只列 K10，实测同时违反 K09 |
| M12 | R03 | R03 | StopBeforeMax 等 | stop 改为 `>=` |
| M13 | R04 | R04 | StopBeforeMax 等 | 丢弃当前 patch |
| M13_R15 | R04 R15 | 相同 | 同上 | 补充：同一轨迹也破坏 LM 更新计数 |
| M14 | R10 R11 | R10 R11 | FlushSkipped | 跳过刷新 |
| M14_deadlock | Deadlock R10 | 相同 | 未跑可达遍 | 保留死锁检测时 TLC 在未解码完的终态停止 |
| M15 | R11 | R11 | FlushNonEmpty | 补零采样点计入输出 |
| M15_R17 | R17 | R17 | 同上 | 补充：补零进入有效输出 |
| M16 | I01 I02 | I01 I02 | MaxTail、BorrowDuringARCompute | 与基线相同，仅凭 tail 借池。轨迹见 InferenceProtocol 报告 |

设计预期与实际的差别只有：M01 主配置先报 VL01 而非 VL04；M11 同时报 K09；M04 额外报 VL01/VL02；M13/M15 的第二目标性质需补充配置才能在 TLC 首错之外单独列出。这些都已记录，没有变体漏检目标性质。
