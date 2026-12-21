"""VoxCPM1.5 AudioVAE 解码器：零 voxcpm 依赖，权重与原 checkpoint 对齐。"""

from .config import AudioVAEConfig
from .vae import AudioVAE

__all__ = ["AudioVAE", "AudioVAEConfig"]
