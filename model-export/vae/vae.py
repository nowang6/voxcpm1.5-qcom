"""VoxCPM1.5 AudioVAE 解码器。音色提取使用原仓完整 AudioVAE。"""

from pathlib import Path

import torch
from torch import nn
from weights import read_weights

from .config import AudioVAEConfig
from .decoder import CausalDecoder


class AudioVAE(nn.Module):
    def __init__(self, config: AudioVAEConfig | None = None):
        if config is None:
            config = AudioVAEConfig()
        super().__init__()

        self.config = config
        self.decoder = CausalDecoder(
            config.latent_dim,
            config.decoder_dim,
            config.decoder_rates,
            depthwise=config.depthwise,
            d_out=1,
        )
        self.latent_dim = config.latent_dim
        self.hop_length = config.hop_length
        self.chunk_size = config.hop_length
        self.sample_rate = config.sample_rate

    # ------------------------------------------------------------------ 权重
    DECODER_PREFIX = "audio_vae.decoder."

    def load_weights(self, path: str | Path) -> None:
        sd = read_weights(path, self.DECODER_PREFIX, strip_prefix=True)
        self.decoder.load_state_dict(sd, strict=True)

    @classmethod
    def from_weights(
        cls,
        weights_dir: str | Path,
        config: AudioVAEConfig | None = None,
        device: str = "cpu",
    ) -> "AudioVAE":
        model = cls(config)
        model.load_weights(Path(weights_dir) / "unified.safetensors")
        model.to(device=device, dtype=torch.float32)
        model.eval()
        return model

    # ------------------------------------------------------------------ 前向
    @torch.no_grad()
    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """z [B, latent_dim, T/hop_length] → audio [B, 1, T]（已过 Tanh，值域 [-1,1]）"""
        return self.decoder(z)
