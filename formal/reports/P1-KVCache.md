# P1 · KVCache 检查报告

## 版本

同 [P0 报告](P0-VaePipeline.md)。规格：`tla/p1/KVCache.tla`。运行目录 `formal/out/full-20261221/`。

## 复现

配置：`KV_Minimal` `(1,2)`、`KV_Normal` `(2,5)`、`KV_Boundary` `(3,4)`、`KV_Full` `(3,3)`、`KV_Release`/`KV_Ordering` `(2,4)`、`KV_Dual` `(2,5)`。

当前 mock 清单 `assets/mock/manifest.json`：`t_prefill=141`，`num_frames=142`。模型使用 assumptions 中的小参数 `(T, Capacity)`，不代入录制长度。

## 边界

一次完整 prefill；单步写 `T+i`；读用前缀 mask。容量已满的用例只检查不能继续写入。计算失败转入清理。

## 搜索

7 个配置均 `complete`，不同状态 6～75，深度不超过 39，单次不足 1 s。

## 结果

K01～K14 全部成立。最后槽位写入、满容量拒绝、prefill arena 释放、读前写、双 LM 进度与轮末对齐均按配置命中。

## 反例

基线无反例。M08 违反 K11，M09 违反 K02/K03，M10 违反 K05，M11 违反 K09/K10。

## 实现对照

持久 KV 在 prefill 内清零；序列阶段 `ggml_cpy` 写 `[0,T)`；单步 `ggml_set_rows`；读取全长 view 加前缀 mask。Base 先于 Residual 提交。模型用小容量覆盖同样的顺序与边界。
