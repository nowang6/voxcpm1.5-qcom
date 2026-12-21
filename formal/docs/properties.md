# P0 与 P1 性质目录

共 66 项安全性质和 10 项活性性质。检查结果见 [reports/](../reports/README.md)。编号作为[实现映射](implementation-mapping.md)与[错误变体](counterexamples.md)的引用依据。下表为规格意图，活性结论以[调度假设](assumptions.md)为前提。按请求 ID 关联等待和返回事件，避免用另一次调用的结果满足当前请求。

## VAE 流水线安全性

| 编号 | 名称 | 判定条件 |
|---|---|---|
| V01 | QueueBounded | 等待队列长度在 0 与容量之间。 |
| V02 | FIFO | 出队及成功消费顺序遵循提交顺序。 |
| V03 | NoDuplicate | 每个任务至多开始消费一次。 |
| V04 | TaskConservation | 每个已接收 ID 恰属排队、在途、完成、丢弃或失败之一。 |
| V05 | NoSubmitAfterClose | 关闭后无成功提交。 |
| V06 | NoDequeueAfterCancel | 取消后不再取新任务。 |
| V07 | IdleBarrier | wait_idle 正常返回判定时队列为空且不忙。 |
| V08 | FinishAtMostOnce | 正常收尾回调至多调用一次。 |
| V09 | DrainBeforeFinish | 获得正常收尾资格前所有提交任务都已完成，正常返回时完成与提交序列相同。 |
| V10 | ErrorPreserved | 检查时优先抛出已保存的原始异常。 |
| V11 | JoinBeforeDestroy | 工作线程依赖的资源在回收线程后才销毁。 |
| V12 | SnapshotOwnership | 从提交到消费期间任务输入快照保持不变。 |
| V13 | NoFalseSuccess | 已知取消或异常时检查不得返回成功。 |

## VAE 流水线活性

| 编号 | 名称 | 判定条件 |
|---|---|---|
| VL01 | SubmitProgress | 阻塞提交最终成功或报告失败。 |
| VL02 | ConsumeProgress | 每个已接收任务最终完成、失败或被丢弃。 |
| VL03 | FinishProgress | finish 请求最终正常返回或报告错误。 |
| VL04 | CancelProgress | 取消后工作线程最终退出。 |
| VL05 | ErrorPropagation | 工作线程异常发生时仍在等待的相关调用最终观察到异常。 |
| VL06 | IdleProgress | 消费排空且无后续提交，或取消、异常发生后，空闲等待最终结束。 |
| VL07 | JoinProgress | 线程退出后等待中的 join 最终完成。 |

## 共享 arena

| 编号 | 名称 | 判定条件 |
|---|---|---|
| A01 | ExclusiveOwner | 同一 arena 同时至多有一张图持有有效占用权。 |
| A02 | ReserveBeforeUse | 首次使用前完成预留。 |
| A03 | InputComplete | 计算开始前已写入所有必要输入。 |
| A04 | InputPreserved | 计算前输入版本仍有效。 |
| A05 | OutputPreserved | 必要输出在读完前未被覆盖。 |
| A06 | NoUseAfterRelease | 释放后不再访问。 |
| A07 | PersistentIsolation | 持久数据不受 arena 复用影响。 |
| A08 | StaticGraph | AR 循环中不重新建图。 |
| A09 | ReserveOnce | 每个受检 CPU arena 在初始化预留后复用。 |
| A10 | NoCrossIteration | 本轮图输入不混入旧轮数据。 |
| A11 | ComputeSuccessBeforeRead | 只有计算成功才读取正常输出。 |
| A12 | NoReleaseWhileBusy | 执行期间不得释放相关资源。 |

## 双 KV

| 编号 | 名称 | 判定条件 |
|---|---|---|
| K01 | ZeroBeforeUse | KV 分配后先清零再使用。 |
| K02 | WriteInBounds | 写入位置满足 0 ≤ pos < Capacity。 |
| K03 | CorrectPosition | 第 i 轮单步写入 T+i。 |
| K04 | NoHistoryOverwrite | 不覆盖已提交的历史槽位。 |
| K05 | WriteBeforeRead | 单步注意力读取当前槽位前 K、V 均已写入。 |
| K06 | ValidMask | 读取时有效前缀与 mask 可见集合一致。 |
| K07 | NoFutureAttention | 任一查询看不到未来位置。 |
| K08 | NoHoles | 已提交前缀的 K、V 均无空洞。 |
| K09 | DualKVProgress | 正常单步时 Base 已提交长度领先 Res 零或一位。 |
| K10 | DualKVAligned | 每轮完整提交后两套长度相等。 |
| K11 | SurvivePrefillRelease | 释放 prefill arena 后持久 KV 仍有效。 |
| K12 | KVIndependent | 两套模型的写入互不覆盖。 |
| K13 | NoUseAfterFree | 释放后无读写。 |
| K14 | SinglePrefill | 同一推理实例至多执行一次完整 prefill。 |

## 自回归循环

| 编号 | 名称 | 判定条件 |
|---|---|---|
| R01 | GenerationBounded | 生成数不超过 effectiveMax。 |
| R02 | CorrectStopSource | 初值为 0，此后读取上一轮 BaseLM 的 stop 标志。 |
| R03 | RespectMinLen | 只有 i 严格大于 minLen 才能触发模型停止。 |
| R04 | StopPatchIncluded | 停止轮的 patch 保留在待输出序列。 |
| R05 | NoGenerationAfterStop | 触发停止后不再生成新 patch。 |
| R06 | PendingBounded | pending 长度不超过 N。 |
| R07 | PatchConservation | 正常路径中已提交块展开后与 pending 拼接等于生成序列。 |
| R08 | NoDuplicatePatch | 有效输出 ID 无重复。 |
| R09 | DecodeOrder | 有效输出 ID 序列是生成序列的前缀。 |
| R10 | FlushComplete | 正常刷新后 pending 为空，所有有效 patch 均已提交。 |
| R11 | SampleCountCorrect | 正常结束时变速前有效采样点数为生成数乘 7056。 |
| R12 | TailExactlyOnce | 正常非空生成只有最后一块标为尾块。 |
| R13 | CorrectMuVersion | 首轮使用种子，之后使用上一轮 ResidualLM 产生的下一轮 mu。 |
| R14 | CorrectCondVersion | 首轮使用参考输入，此后使用上一轮 patch。 |
| R15 | CorrectLMUpdateCount | stop 退出更新 G−1 次，仅上限退出更新 G 次。 |
| R16 | WarmupExcluded | 预热音频不进入正式输出。 |
| R17 | PaddingExcluded | 补零部分不计入有效输出。 |

## 组合安全性

| 编号 | 名称 | 判定条件 |
|---|---|---|
| I01 | ThreadPoolExclusive | 假定线程池要求独占时，AR 和借池 VAE 的使用区间无重叠。 |
| I02 | SafeTailHandoff | VAE 借池前 AR 已交出后续使用权。 |
| I03 | ReturnBorrowedPool | 解码成功或失败离开借池区域时均已解绑并恢复线程设置。 |
| I04 | NoArenaCrossAccess | VAE 不读取已被 AR 覆盖的输入空间。 |
| I05 | SnapshotBeforeSubmit | 入队前任务已拥有完整输入快照。 |
| I06 | NoKVAfterStop | 模型 stop 触发后不再更新 KV。 |
| I07 | DrainBeforeAudioFinish | 正常音频收尾前所有块已完成。 |
| I08 | JoinBeforeResourceRelease | 回收工作线程后才释放其依赖资源。 |
| I09 | NoSuccessfulOutputOnFailure | 异常路径不能报告正常合成完成。 |
| I10 | EndToEndPatchConservation | 正常完成时有效输出 ID 序列等于全部生成 ID 序列。 |

## 组合活性

| 编号 | 名称 | 判定条件 |
|---|---|---|
| IL01 | EngineProgress | 启动后最终正常完成、失败或取消。 |
| IL02 | StopProgress | 触发模型停止后最终完成音频收尾、失败或取消。 |
| IL03 | ShutdownProgress | 已创建工作线程的引擎开始关闭后最终回收该线程。 |
