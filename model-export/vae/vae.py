"""AudioVAE 封装（CausalEncoder + CausalDecoder），逻辑对齐 VoxCPM-0.5B audio_vae.py L281-377。

与原实现的差异：
- 权重从本仓导出的 safetensors 加载（from_weights），不依赖 audiovae.pth；
- encode 直接返回 mu 张量（原实现同样只取 mu，此处去掉 dict 包装便于端侧对接）；
- 推理仓用途，encode/decode 包裹 torch.no_grad。
"""

import math
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch import nn

from .config import AudioVAEConfig
from .decoder import CausalDecoder
from .encoder import CausalEncoder


class AudioVAE(nn.Module):
    def __init__(self, config: AudioVAEConfig | None = None):
        if config is None:
            config = AudioVAEConfig()
        super().__init__()

        self.config = config
        self.encoder = CausalEncoder(
            config.encoder_dim,
            config.latent_dim,
            config.encoder_rates,
            depthwise=config.depthwise,
        )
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
        """从统一权重文件（unified.safetensors）加载 decoder，fp32。

        键 audio_vae.decoder.* strip 前缀后 strict 加载；encoder 不在统一导出
        范围内，保持随机初始化（仅 shape/encode 类测试使用，勿用于对拍）。
        """
        full = load_file(str(path), device="cpu")
        sd = {
            k.removeprefix(self.DECODER_PREFIX): v
            for k, v in full.items()
            if k.startswith(self.DECODER_PREFIX)
        }
        assert sd, f"{path} 中无 {self.DECODER_PREFIX}* 键"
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
    def preprocess(self, audio_data: torch.Tensor, sample_rate: int | None = None) -> torch.Tensor:
        """右侧补零到 hop_length(640) 的整数倍，与原实现 L335-344 一致。"""
        if sample_rate is None:
            sample_rate = self.sample_rate
        assert sample_rate == self.sample_rate
        pad_to = self.hop_length
        length = audio_data.shape[-1]
        right_pad = math.ceil(length / pad_to) * pad_to - length
        return nn.functional.pad(audio_data, (0, right_pad))

    @torch.no_grad()
    def encode(self, audio_data: torch.Tensor, sample_rate: int | None = None) -> torch.Tensor:
        """audio [B,1,T]（或 [B,T]）→ mu [B, latent_dim, T/hop_length]"""
        if audio_data.ndim == 2:
            audio_data = audio_data.unsqueeze(1)
        audio_data = self.preprocess(audio_data, sample_rate)
        return self.encoder(audio_data)["mu"]

    @torch.no_grad()
    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """z [B, latent_dim, T/hop_length] → audio [B, 1, T]（已过 Tanh，值域 [-1,1]）"""
        return self.decoder(z)
