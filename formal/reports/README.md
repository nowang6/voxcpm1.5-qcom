# 模型检查报告

2026-12-21 已执行 TLC。结论只适用于记录的有限参数与抽象，不能替代 L0～L4 数值验收、听感或端侧 RTF。

| 报告 | 内容 |
|---|---|
| [P0-VaePipeline.md](P0-VaePipeline.md) | V01～V13、VL01～VL07 |
| [P1-ArenaLifecycle.md](P1-ArenaLifecycle.md) | A01～A12 |
| [P1-KVCache.md](P1-KVCache.md) | K01～K14 |
| [P1-ARLoop.md](P1-ARLoop.md) | R01～R17 |
| [P1-InferenceProtocol.md](P1-InferenceProtocol.md) | I01～I10、IL01～IL03；基线违反 I01/I02 |
| [Mutations.md](Mutations.md) | M01～M16 与补充轨迹 |

复现：`bash formal/scripts/fetch_tools.sh`，再 `bash formal/scripts/run_all.sh --jobs 4`。jar 位于 `~/.local/share/tlaplus/tla2tools-1.8.0.jar`。

## 汇总结论

- 全量 64 个配置完整结束，无超时。基线中 V/VL、A、K、R 全部通过。
- InferenceProtocol 在 `HandoffExplicit=FALSE`（当前实现：仅凭 tail 借池）下违反 I01、I02；对照模型与关闭借池配置通过。这是模型层确认，不代表设备已发生故障。
- 16 个错误变体均命中目标性质。M01 主配置先给出 VL01，VL04 见补充配置。M13 的 R15、M15 的 R17 因 TLC 一次只强调首个不变式，用补充配置记录。

每个配置的字段仍按下列模板解释。

| 项目 | 内容 |
|---|---|
| 版本 | 工程提交、未提交改动、规格版本、TLC 版本 |
| 复现 | 模块、配置、常量、故障触发点、执行命令 |
| 边界 | 环境假设、公平性、终态条件、未覆盖路径 |
| 搜索 | 生成状态数、不同状态数、搜索深度、耗时、是否完整结束 |
| 结果 | 按编号记录安全性、活性、死锁及目标分支可达性 |
| 反例 | 预期与实际性质、轨迹位置、首次违规或循环段 |
| 实现对照 | 函数、同步点、差异、回归用例与处理结论 |

未运行、未完成或前件不可达的检查单独标记。结论限定在[实际检查范围](../docs/assumptions.md)内。
