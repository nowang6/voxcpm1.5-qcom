# 错误变体配置

每次只改一个行为，判定性质与基线相同。`M01.cfg`～`M16.cfg` 是矩阵入口；`M01_VL04.cfg`、`M13_R15.cfg`、`M14_deadlock.cfg`、`M15_R17.cfg` 记录 TLC 一次只报告首个活性反例或死锁时的补充轨迹。

运行：`bash formal/scripts/check_mutants.sh`。
