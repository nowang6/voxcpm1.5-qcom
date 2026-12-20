"""VAE 配置，字段取值对齐 VoxCPM1.5 的 AudioVAEConfig（audio_vae.py L271-279）。

checkpoint（/data/models/VoxCPM1.5/audiovae.pth）metadata.kwargs 仅含
{sample_rate: 44100}，config.json 的 audio_vae_config 与以下默认值逐项一致。
与原 AudioVAEConfig 的差异：
- use_noise_block=False（checkpoint 即如此），decoder 不再暴露该开关；
- 单个配置同时描述 encoder 与 decoder（rates 互为镜像），不再拆分。
"""

from math import prod

from pydantic import BaseModel


class AudioVAEConfig(BaseModel):
    encoder_dim: int = 64
    encoder_rates: list[int] = [2, 3, 6, 7, 7]
    latent_dim: int = 64
    decoder_dim: int = 2048
    decoder_rates: list[int] = [7, 7, 6, 3, 2]
    depthwise: bool = True
    sample_rate: int = 44100

    @property
    def hop_length(self) -> int:
        """每个 latent 帧对应的音频采样点数 = prod(encoder_rates) = 1764。"""
        return prod(self.encoder_rates)
