# P1 · ArenaLifecycle 检查报告

## 版本

同 [P0 报告](P0-VaePipeline.md)。规格：`tla/p1/ArenaLifecycle.tla`。运行目录 `formal/out/full-20261221/`。

## 复现

配置：`Arena_R123.cfg`、`Arena_R123_fault.cfg`、`Arena_R3_feat.cfg`。

## 边界

- 只约束共享 gallocr 的图。默认 BaseLM 与 ResidualLM；`Arena_R3_feat` 加入 FeatEnc。
- 动作为程序序，arena 契约全部作为不变式。循环内不重新 reserve。
- 计算失败为可选故障，失败后进入清理。

## 搜索

| 配置 | 生成 | 不同 | 深度 | 耗时 s | 状态 |
|---|---:|---:|---:|---:|---|
| Arena_R123 | 474 | 318 | 47 | 0 | complete |
| Arena_R123_fault | 582 | 390 | 47 | 1 | complete |
| Arena_R3_feat | 594 | 402 | 60 | 1 | complete |

## 结果

A01～A12 全部成立。建图、prefill arena 释放、图切换、多输入、轮次完成与计算失败清理均可达。

## 反例

基线无反例。M06 违反 A04，M07 违反 A05。

## 实现对照

- 引擎在循环外建图，循环内 `tensor_set` 后立即 `compute`。模型按此程序序。
- **A09 与代码的差异**：实现会在建图期对共享 arena 做多次 `reserve`+`alloc`（每张图一次），AR 循环内不再 reserve。模型把初始化预留抽象成一次 `Reserve`，A09 检查 `reserveCount <= 1`。循环内不重分配这一点与代码一致；建图期多次 reserve 未逐次建模。
- “释放 prefill arena”只释放图元数据，gallocr 缓冲区复用，对应 A07。
