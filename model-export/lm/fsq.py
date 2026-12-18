"""FSQ 标量量化层，逻辑逐行对齐 VoxCPM-0.5B scalar_quantization_layer.py。

推理（eval）走真实量化分支：round(tanh(x)·scale)/scale（19 个电平：
-1, -8/9, …, 1），不跳过、不用 STE；训练分支（STE）保留以与原文件一致。
"""

import torch
from torch import nn


class ScalarQuantizationLayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, latent_dim: int = 64, scale: int = 9):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.latent_dim = latent_dim
        self.scale = scale

        self.in_proj = nn.Linear(in_dim, latent_dim)
        self.out_proj = nn.Linear(latent_dim, out_dim)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        hidden = self.in_proj(hidden)
        hidden = torch.tanh(hidden)

        if self.training:
            quantized = torch.round(hidden * self.scale) / self.scale
            hidden = hidden + (quantized - hidden).detach()
        else:
            hidden = torch.round(hidden * self.scale) / self.scale

        return self.out_proj(hidden)
