"""VoxCPMLocDiT 独立实现（CFM 单步估计器），逻辑对齐 VoxCPM-0.5B locdit/local_dit.py。

与原实现的差异：
- 权重从本仓导出的 safetensors 加载（from_weights），不依赖 pytorch_model.bin；
- decoder 为本仓零依赖 MiniCPM 子集（dit/minicpm.py），只返回 hidden；
- 推理仓用途，forward 包裹 torch.no_grad。
"""

import math
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file
from torch import nn

from .config import DitConfig
from .minicpm import MiniCPMModel


def detect_use_distill(weights_dir: str | Path) -> bool:
    """探测统一权重文件是否为 CFG 蒸馏版（含 dit.cfg_mlp.* 键）。只读 header。"""
    path = Path(weights_dir) / "unified.safetensors"
    with safe_open(str(path), framework="pt", device="cpu") as f:
        return "dit.cfg_mlp.linear_1.weight" in f.keys()  # noqa: SIM118 —— safe_open 未实现 __contains__，不能用 in


class SinusoidalPosEmb(nn.Module):
    """与原实现一致：emb = exp(arange(half) * -log(10000)/(half-1))，scale=1000。"""

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        assert self.dim % 2 == 0, "SinusoidalPosEmb requires dim to be even"

    def forward(self, x: torch.Tensor, scale: float = 1000) -> torch.Tensor:
        if x.ndim < 1:
            x = x.unsqueeze(0)
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, dtype=x.dtype, device=x.device) * -emb)
        emb = scale * x.unsqueeze(1) * emb.unsqueeze(0)
        return torch.cat((emb.sin(), emb.cos()), dim=-1)


class TimestepEmbedding(nn.Module):
    def __init__(self, in_channels: int, time_embed_dim: int):
        super().__init__()
        self.linear_1 = nn.Linear(in_channels, time_embed_dim, bias=True)
        self.act = nn.SiLU()
        self.linear_2 = nn.Linear(time_embed_dim, time_embed_dim, bias=True)

    def forward(self, sample: torch.Tensor) -> torch.Tensor:
        return self.linear_2(self.act(self.linear_1(sample)))


class VoxCPMLocDiT(nn.Module):
    """Diffusion Transformer 单步估计器：一次前向输出速度场 v_pred。"""

    def __init__(self, config: DitConfig | None = None):
        if config is None:
            config = DitConfig()
        super().__init__()
        self.config = config
        self.in_channels = config.in_channels
        self.out_channels = config.in_channels

        self.in_proj = nn.Linear(config.in_channels, config.hidden_size, bias=True)
        self.cond_proj = nn.Linear(config.in_channels, config.hidden_size, bias=True)
        self.out_proj = nn.Linear(config.hidden_size, self.out_channels, bias=True)

        self.time_embeddings = SinusoidalPosEmb(config.hidden_size)
        self.time_mlp = TimestepEmbedding(config.hidden_size, config.hidden_size)
        self.delta_time_mlp = TimestepEmbedding(config.hidden_size, config.hidden_size)
        # CFG 蒸馏：引导强度 w 的嵌入（linear_1→SiLU→linear_2，与 time_mlp 同构）。
        # 条件创建：base 权重无 cfg_mlp 键，strict 加载要求模块与权重键集一致。
        if config.use_distill:
            self.cfg_mlp = TimestepEmbedding(config.hidden_size, config.hidden_size)

        self.decoder = MiniCPMModel(config)

    # ------------------------------------------------------------------ 权重
    DIT_PREFIX = "dit."

    def load_weights(self, path: str | Path) -> None:
        """从统一权重文件（unified.safetensors）加载，键 dit.* strip 前缀，fp32。"""
        full = load_file(str(path), device="cpu")
        sd = {
            k.removeprefix(self.DIT_PREFIX): v
            for k, v in full.items()
            if k.startswith(self.DIT_PREFIX)
        }
        assert sd, f"{path} 中无 {self.DIT_PREFIX}* 键"
        self.load_state_dict(sd, strict=True)

    @classmethod
    def from_weights(
        cls,
        weights_dir: str | Path,
        config: DitConfig | None = None,
        device: str = "cpu",
    ) -> "VoxCPMLocDiT":
        if config is None:
            # 蒸馏权重（含 cfg_mlp 键）自动切蒸馏结构，与文件键集保持一致
            config = DitConfig(use_distill=detect_use_distill(weights_dir))
        model = cls(config)
        model.load_weights(Path(weights_dir) / "unified.safetensors")
        model.to(device=device, dtype=torch.float32)
        model.eval()
        return model

    # ------------------------------------------------------------------ 前向
    @torch.no_grad()
    def forward(
        self,
        x: torch.Tensor,
        mu: torch.Tensor,
        t: torch.Tensor,
        cond: torch.Tensor,
        dt: torch.Tensor,
        w: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        x:    [B, C, T]  当前时间步的噪声/中间 latent（一个 patch）
        mu:   [B, H]     LM 条件向量（lm_to_dit_proj + res_to_dit_proj）
        t:    [B]        当前扩散时间步
        cond: [B, C, T'] 上一帧音频 latent patch（prefix 条件）
        dt:   [B]        步长（非 mean_mode 下恒 0）
        w:    [B]        可选 CFG 引导强度（蒸馏学生：w 嵌入叠加到时间条件，
                         单次前向复现 CFG 组合速度场；None 即普通前向）
        返回: [B, C, T]  速度场 v_pred
        """
        x = self.in_proj(x.transpose(1, 2).contiguous())

        cond = self.cond_proj(cond.transpose(1, 2).contiguous())
        prefix = cond.size(1)

        t = self.time_embeddings(t).to(x.dtype)
        t = self.time_mlp(t)
        dt = self.time_embeddings(dt).to(x.dtype)
        dt = self.delta_time_mlp(dt)
        t = t + dt
        if w is not None:
            w = self.time_embeddings(w).to(x.dtype)
            w = self.cfg_mlp(w)
            t = t + w  # 与时间条件同路注入首 token（蒸馏单前向 CFG 的关键通路）

        x = torch.cat([(mu + t).unsqueeze(1), cond, x], dim=1)
        hidden = self.decoder(x)
        hidden = hidden[:, prefix + 1 :, :]
        hidden = self.out_proj(hidden)

        return hidden.transpose(1, 2).contiguous()
