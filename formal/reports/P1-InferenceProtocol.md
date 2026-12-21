# P1 · InferenceProtocol 检查报告

## 版本

同 [P0 报告](P0-VaePipeline.md)。规格：`tla/p1/InferenceProtocol.tla`。运行目录 `formal/out/full-20261221/`。

## 复现

| 配置 | 关键常量 | 期望 |
|---|---|---|
| IP_baseline_M1-4 | BorrowEnabled=TRUE，HandoffExplicit=FALSE，容量 1，上限 1～4 | 违反 I01 I02 |
| IP_control_M1-4 | HandoffExplicit=TRUE | 通过 |
| IP_noborrow_M1-4 | BorrowEnabled=FALSE | 通过 |
| IP_decodefail_M1-4 | 对照交接，Faults={decode} | 通过 |
| TailHandoff_M3_cap{1,2} | 对照，上限 3 | 通过 |
| TailHandoff_M6_cap{1,2} | 对照，上限 6 | 通过 |

## 边界

- P0 已检查流水线锁与条件变量，本模型抽象队列、关闭、取消、异常与 join。
- AR 每张图的 compute 占用 `arPoolUsers`；VAE 仅在尾块且允许借池时加入同一集合。集合允许重叠，由 I01 判定。
- `HandoffExplicit=FALSE` 表示当前实现：仅凭 tail 借池。TRUE 时 VAE 等到 `arHandoff`。
- 未建模真实 ggml 线程池并发契约，也未上板复现。

## 搜索

| 配置 | 生成 | 不同 | 深度 | 耗时 s | 违反 |
|---|---:|---:|---:|---:|---|
| IP_baseline_M1-4 | 5637 | 3687 | 71 | 5 | I01 I02 |
| IP_control_M1-4 | 3801 | 2563 | 71 | 2 | 无 |
| IP_noborrow_M1-4 | 3773 | 2497 | 70 | 2 | 无 |
| IP_decodefail_M1-4 | 6492 | 4201 | 72 | 2 | 无 |
| TailHandoff_M3_cap1 | 1634 | 1224 | 54 | 1 | 无 |
| TailHandoff_M3_cap2 | 1634 | 1224 | 54 | 2 | 无 |
| TailHandoff_M6_cap1 | 11335 | 7049 | 97 | 3 | 无 |
| TailHandoff_M6_cap2 | 11682 | 7196 | 97 | 3 | 无 |

全部完整结束，无死锁、无超时。所列 Reach 均命中。

## 结果

- 基线：I03～I10 与 IL01～IL03 成立；**I01、I02 不成立**。
- 对照与 noborrow：I01～I10、IL01～IL03 全部成立。
- decodefail：解码失败可达，失败后解绑再传播，回收顺序满足 I03/I08/I09。

## 反例

轨迹见 [traces/M16-I02.txt](traces/M16-I02.txt)、[traces/IP_baseline-I01.txt](traces/IP_baseline-I01.txt)。

M16 / 基线首次 I02：`maxLen=3`、`minLen=3`、`i=2`。AR 提交 `ids=<<1,2,3>>` 且 `tail=TRUE` 的满块后进入 `StopCheck`。因 `i > minLen` 不成立，即使 `lastStopFlag=1` 也不停止。VAE 仅凭 tail 借池，此时 `arNoMoreCompute=FALSE`、`arHandoff=FALSE`，违反 I02。

随后基线 I01：VAE 仍绑定 AR 池（`vaeBound=TRUE`，`arPoolUsers={"AR","VAE"}`），AR 已进入 FeatEnc compute（`pcAR="FeatEnd"`，`arComputing="FeatEnc"`）。这就是“完整尾块与上限同时出现、stop 未命中、AR 继续 LM 步”的交错。

## 实现对照

- 提交：`run_ar_loop` 在 L1287～1292 按 `plan_block` 提交，tail 在上限帧或已预告 stop 时为真，且发生在 L1317 的 stop 判定之前。
- 借池：`consume_vae_task` L368～387，条件为 `task.tail && parallel_vae && ar_threads>0 && ar_threadpool_`。注释写“AR 循环已退出”，但上限满块提交后循环尚未退出。
- 仅上限且 `M=N=3` 时，提交尾块后 AR 仍执行 FeatEncoder、BaseLM、ResidualLM。
- 对照模型要求借池前 `arHandoff`，在同一参数下 I01/I02 成立。
- 是否修改实现（例如提交上限尾块前记录交接，或借池前等待 AR 结束）不在本次范围。模型反例不能单独证明设备已发生数据竞争。
- 异常路径：引擎先 `vae_pipeline_.reset()` 再释放变速器，对应 I08。解码失败时实现先解绑再抛出，对应 I03。
