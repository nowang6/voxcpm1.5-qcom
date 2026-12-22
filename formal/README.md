# VoxCPM1.5 推理运行时的 TLA+ 验证

**状态：已实现并执行 TLC（2026-12-22）。** 本目录独立于导出、量化和推理工程。检查针对 CPU 推理的调度、资源生命周期和数据完整性。模型检查不能替代 L0～L4 数值验收、听感或端侧 RTF 实测。

先读[架构与决策](../docs/architecture.md)和[推理说明](../inference/README.md)，再读[总体设计](docs/design.md)。检查结果见[报告索引](reports/README.md)。

| 文档 | 用途 |
|---|---|
| [总体设计](docs/design.md) | 五个模型的状态、动作、组合方式和验收计划 |
| [假设与检查矩阵](docs/assumptions.md) | 公平性、有限边界、故障注入和配置 |
| [性质目录](docs/properties.md) | 66 项安全性质、10 项活性性质 |
| [实现映射](docs/implementation-mapping.md) | C++ 对照点和尾块借用线程池的交接顺序 |
| [反例设计](docs/counterexamples.md) | 16 个错误变体和预期轨迹 |
| [报告](reports/README.md) | 2026-12-22 的 TLC 结果 |

## 目录约定

- `tla/common/`：公共序列与集合函数。
- `tla/p0/`：VaePipeline 及配置。
- `tla/p1/`：ArenaLifecycle、KVCache、ARLoop、InferenceProtocol 及配置。
- `tla/mutations/`：错误变体配置。
- `scripts/`：下载 TLC、运行矩阵、核对变体与汇总。
- `reports/`：检查报告与小轨迹。`out/` 为本地 TLC 产物，不入库。

## 运行

```bash
bash formal/scripts/fetch_tools.sh
bash formal/scripts/run_all.sh --jobs 4
bash formal/scripts/check_mutants.sh
```

`tla2tools.jar` 放在仓库外的 `~/.local/share/tlaplus/`。受限网络可先设置 `https_proxy=http://localhost:7890`。
