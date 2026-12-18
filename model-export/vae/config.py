"""VAE 配置，字段取值对齐 VoxCPM-0.5B 的 AudioVAEConfig 默认值（audio_vae.py L270-278）。

checkpoint（/data/models/VoxCPM-0.5B/audiovae.pth）metadata.kwargs 仅含
{sample_rate: 16000}，其余字段即以下默认值。
与原 AudioVAEConfig 的差异：
- use_noise_block=False（checkpoint 即如此），decoder 不再暴露该开关；
- 单个配置同时描述 encoder 与 decoder（rates 互为镜像），不再拆分。
"""

from math import prod

from pydantic import BaseModel


class AudioVAEConfig(BaseModel):
    encoder_dim: int = 128
    encoder_rates: list[int] = [2, 5, 8, 8]
    latent_dim: int = 64
    decoder_dim: int = 1536
    decoder_rates: list[int] = [8, 8, 5, 2]
    depthwise: bool = True
    sample_rate: int = 16000

    @property
    def hop_length(self) -> int:
        """每个 latent 帧对应的音频采样点数 = prod(encoder_rates) = 640。"""
        return prod(self.encoder_rates)
