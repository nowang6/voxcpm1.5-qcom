# P1 · ARLoop 检查报告

## 版本

同 [P0 报告](P0-VaePipeline.md)。规格：`tla/p1/ARLoop.tla`。运行目录 `formal/out/full-20261221/`。

## 复现

配置：`ARLoop_M1-7_N1-3.cfg`、`ARLoop_M3_N3.cfg`、`ARLoop_M4_N3.cfg`。

## 边界

- stop 条件：`i > minLen` 且上一轮 BaseLM 标志为 1；break 在 LM 步之前。
- 满 N 确定逻辑分块，实际入队时机见 [InferenceProtocol](P1-InferenceProtocol.md)。上限帧或已预告 stop 的完整块标 tail。出口对非空 pending 补零刷新。
- 每个 patch 7056 个采样点。预热与补零不计入有效输出。
- N=1、2 只在独立模型 `M1-7_N1-3` 中探索。
- 本模型只有安全性质。

## 搜索

| 配置 | 生成 | 不同 | 深度 | 耗时 s |
|---|---:|---:|---:|---:|
| ARLoop_M1-7_N1-3 | 4336 | 3820 | 38 | 1 |
| ARLoop_M3_N3 | 211 | 179 | 16 | 0 |
| ARLoop_M4_N3 | 469 | 399 | 21 | 0 |

均完整结束。

## 结果

R01～R17 全部成立。stop 早于上限、stop 恰在上限、仅上限、满块尾块、非满刷新与空刷新均可达。`ARLoop_M3_N3` 因上限等于 3，stop 尾块目标不适用，配置未列该 Reach。

## 反例

基线无反例。M12 违反 R03，M13 违反 R04，M14 违反 R10/R11，M15 违反 R11（R17 见补充配置）。

## 实现对照

对照 `run_ar_loop`、`ar_control::should_stop` / `plan_block`、`vae_flush`。当前源码行号：提交判定约 L1287～1292，stop 判定 L1317，循环出口 `vae_flush` L1406。stop 帧仍进入解码序列。
