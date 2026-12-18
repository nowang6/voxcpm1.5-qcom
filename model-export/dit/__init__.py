"""VoxCPM UnifiedCFM 单步估计器（VoxCPMLocDiT）独立实现：零 voxcpm 依赖，权重与原 checkpoint 对齐。"""

from .config import DitConfig
from .dit import VoxCPMLocDiT
from .sampler import sample_patch

__all__ = ["DitConfig", "VoxCPMLocDiT", "sample_patch"]
