"""Residual LM 单步解码导出模块：residual_lm + mu 拼接（lm_to_dit_proj / res_to_dit_proj）。

逻辑对齐 VoxCPM-0.5B voxcpm.py 自回归循环中的调用口径（_inference L895-899）：

    lm_hidden = fsq_layer(base_lm.forward_step(curr_embed_step, pos))   # 阶段③
    residual_input = lm_hidden + curr_embed_step                        # 加法顺序如此
    residual_hidden = residual_lm.forward_step(residual_input, pos)
    # mu 拼接（voxcpm.py L857-859，作用在 fsq 后的 lm_hidden 上）：
    mu = lm_to_dit_proj(fsq_lm_hidden) + res_to_dit_proj(residual_hidden)

residual_lm 与 base_lm 同构（MiniCPMModel，lm_config 深拷贝仅改
num_hidden_layers=6 / vocab_size=0 → embed_tokens=Identity，voxcpm.py L147-152），
故复用 lm/minicpm.py 的全部单步实现（forward_step / 静态 KV cache /
LongRoPE），本模块只负责模块组装、权重加载与 mu 拼接。

与参考实现的差异：
- 权重从本仓导出的 unified.safetensors 加载（from_weights）；
- residual_lm 无 embed_tokens 权重（Identity，checkpoint 中亦无该键）；
- 推理仓用途，forward_step 包裹 torch.no_grad。
"""

from pathlib import Path

import torch
from safetensors.torch import load_file
from torch import nn

from .config import LmConfig
from .minicpm import MiniCPMModel


class ResidualLMStep(nn.Module):
    """阶段④导出单元：一次自回归单步（含独立 KV cache 更新与 mu 拼接输出）。"""

    def __init__(self, config: LmConfig | None = None):
        if config is None:
            config = LmConfig()
        super().__init__()
        self.config = config

        # lm_config 深拷贝仅改层数与 vocab_size=0（对齐 voxcpm.py L147-152，
        # embed_tokens=Identity，checkpoint 中亦无该键）；其余
        # hidden/heads/rope 与 base_lm 完全一致，复用同一 MiniCPMModel
        res_cfg = config.model_copy(
            update={"num_hidden_layers": config.residual_num_hidden_layers, "vocab_size": 0}
        )
        self.residual_lm = MiniCPMModel(res_cfg)
        self.lm_to_dit_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=True)
        self.res_to_dit_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=True)

    # ------------------------------------------------------------------ 权重
    # unified.safetensors 中的三个前缀（residual_lm 无 embed_tokens 键）
    WEIGHT_PREFIXES = ("residual_lm.", "lm_to_dit_proj.", "res_to_dit_proj.")

    def load_weights(self, path: str | Path) -> None:
        """从统一权重文件（unified.safetensors）加载，strip 前缀，fp32。"""
        full = load_file(str(path), device="cpu")
        sd = {k: v for k, v in full.items() if k.startswith(self.WEIGHT_PREFIXES)}
        assert sd, f"{path} 中无 residual_lm.*/lm_to_dit_proj.*/res_to_dit_proj.* 键"
        self.load_state_dict(sd, strict=True)

    @classmethod
    def from_weights(
        cls,
        weights_dir: str | Path,
        config: LmConfig | None = None,
        device: str = "cpu",
    ) -> "ResidualLMStep":
        model = cls(config)
        model.load_weights(Path(weights_dir) / "unified.safetensors")
        model.to(device=device, dtype=torch.float32)
        model.eval()
        return model

    # ------------------------------------------------------------------ KV cache
    def setup_cache(
        self,
        batch_size: int = 1,
        device: str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        """分配静态定长 KV cache buffer（[2, 6, B, 2, max_length, 64]，独立于③）。"""
        self.residual_lm.setup_cache(batch_size, self.config.max_length, device, dtype)

    def inject_mock_kv(self, t_past: int, seed: int = 0) -> None:
        """把 mock 的 past_kv（randn）灌入各层 cache 并置 current_length。

        阶段④输入为 mock：调用方按不同 T_past（0/10/50/100…）分别灌入，
        观察 KV cache 增长对耗时/数值的影响。需在 setup_cache 后调用。
        """
        cache = self.residual_lm.kv_cache
        assert cache is not None, "先调用 setup_cache()"
        assert t_past <= cache.max_length, f"T_past {t_past} > max_length {cache.max_length}"

        gen = torch.Generator(device="cpu").manual_seed(seed)
        nkv, dim = self.config.num_key_value_heads, self.config.head_dim
        for i in range(cache.num_layers):
            k = torch.randn(1, nkv, t_past, dim, generator=gen).to(cache.kv_cache.device)
            v = torch.randn(1, nkv, t_past, dim, generator=gen).to(cache.kv_cache.device)
            cache.kv_cache[0, i][:, :, :t_past, :] = k
            cache.kv_cache[1, i][:, :, :t_past, :] = v
        cache.current_length = t_past

    # ------------------------------------------------------------------ 前向
    @torch.no_grad()
    def forward_step(
        self,
        fsq_lm_hidden: torch.Tensor,
        input_embed: torch.Tensor,
        position_id: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """单步解码 + mu 拼接。

        fsq_lm_hidden: [B, 1024] 阶段③ fsq 量化后的 hidden（本阶段为 mock）
        input_embed:   [B, 1024] 同阶段③输入（curr_embed_step，本阶段为 mock）
        position_id:   [1] 当前位置（同③，两套 cache 同步步进）
        返回:
            residual_hidden: [B, 1024] residual_lm 末层 norm 输出
            mu:              [B, 1024] lm_to_dit_proj(fsq_lm_hidden)
                             + res_to_dit_proj(residual_hidden)，供阶段②
        KV cache 在各层 attention 内 in-place 更新（独立于③的 6 层 buffer）。
        """
        residual_input = fsq_lm_hidden + input_embed
        residual_hidden = self.residual_lm.forward_step(residual_input, position_id)
        mu = self.lm_to_dit_proj(fsq_lm_hidden) + self.res_to_dit_proj(residual_hidden)
        return {
            "residual_hidden": residual_hidden,
            "mu": mu,
        }
