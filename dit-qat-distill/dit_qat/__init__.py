"""VoxCPM1.5 第二阶段 DiT 量化感知蒸馏（QAT）。

模块划分：
- env / model        路径常量、cfg-distill 模型源码加载、检查点加载
- fakequant / ggml_ref  与 ggml 参考实现字节一致的 Q8_0 / Q4_0 / F16 伪量化
- layouts / apply    六种布局（F/P/M/A/B/C）及其套用到估计器
- solver             与 model-export verify_distill 对齐的 10 步蒸馏求解器
- data / losses / metrics  LMDB 读取、E(e)/Lv/Ltraj、开发集逐步指标
- ptq_replay / train / export  三个 CLI

本包不安装为 site-packages 包，从 dit-qat-distill/ 目录以 `python -m dit_qat.xxx` 运行。
"""

__version__ = "0.1.0"
