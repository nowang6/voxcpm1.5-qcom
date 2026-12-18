"""Base LM 单步解码导出模块：base_lm + fsq_layer + stop 头一个整体。

逻辑对齐 VoxCPM-0.5B voxcpm.py 自回归循环中的调用口径：
    raw_hidden = base_lm.forward_step(input_embed, position_id)
    fsq_hidden = fsq_layer(raw_hidden)                      # 真实量化，不跳过
    stop_logits = stop_head(stop_actn(stop_proj(fsq_hidden)))  # 作用在量化后 hidden

端上胶水（不导出）负责：stop argmax==1 且步数 > min_len 时停止、把
fsq_hidden 同时喂给 residual_lm（阶段④）与 lm_to_dit_proj（mu 拼接）。

与参考实现的差异：
- 权重从本仓导出的 unified.safetensors 加载（from_weights），不依赖
  pytorch_model.bin；
- embed_tokens（阶段⑤' Prefill 文本嵌入用）随 unified.safetensors 一起
  导出/加载；单步路径本身不使用（输入是连续 embedding），仅占内存；
- 推理仓用途，forward_step 包裹 torch.no_grad。
"""

from pathlib import Path

import torch
from safetensors.torch import load_file
from torch import nn

from .config import LmConfig
from .fsq import ScalarQuantizationLayer
from .minicpm import MiniCPMModel


class BaseLMStep(nn.Module):
    """阶段③导出单元：一次自回归单步（含 KV cache 更新与 stop 判定输出）。"""

    def __init__(self, config: LmConfig | None = None):
        if config is None:
            config = LmConfig()
        super().__init__()
        self.config = config

        self.base_lm = MiniCPMModel(config)
        self.fsq_layer = ScalarQuantizationLayer(
            config.hidden_size,
            config.hidden_size,
            latent_dim=config.fsq_latent_dim,
            scale=config.fsq_scale,
        )
        self.stop_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=True)
        self.stop_actn = nn.SiLU()
        self.stop_head = nn.Linear(config.hidden_size, 2, bias=False)

    # ------------------------------------------------------------------ 权重
    # unified.safetensors 中的四个前缀（含 base_lm.embed_tokens，stop_actn 无参数）
    WEIGHT_PREFIXES = ("base_lm.", "fsq_layer.", "stop_proj.", "stop_head.")

    def load_weights(self, path: str | Path) -> None:
        """从统一权重文件（unified.safetensors）加载，strip 前缀，fp32。"""
        full = load_file(str(path), device="cpu")
        sd = {k: v for k, v in full.items() if k.startswith(self.WEIGHT_PREFIXES)}
        assert sd, f"{path} 中无 base_lm.*/fsq_layer.*/stop_* 键"
        self.load_state_dict(sd, strict=True)

    @classmethod
    def from_weights(
        cls,
        weights_dir: str | Path,
        config: LmConfig | None = None,
        device: str = "cpu",
    ) -> "BaseLMStep":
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
        """分配静态定长 KV cache buffer（[2, 24, B, 2, max_length, 64]）。"""
        self.base_lm.setup_cache(batch_size, self.config.max_length, device, dtype)

    def inject_mock_kv(self, t_past: int, seed: int = 0) -> None:
        """把 mock 的 past_kv（randn）灌入各层 cache 并置 current_length。

        阶段③输入为 mock：调用方按不同 T_past（0/10/50/100…）分别灌入，
        观察 KV cache 增长对耗时/数值的影响。需在 setup_cache 后调用。
        """
        cache = self.base_lm.kv_cache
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
        input_embed: torch.Tensor,
        position_id: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """单步解码。

        input_embed: [B, 1024] 上一步预测 patch 经 feat_encoder +
                     enc_to_lm_proj 后的 embedding（curr_embed_step，本阶段为 mock）
        position_id: [1] 当前位置（同时驱动 RoPE 索引、cache 写入、mask 阈值）
        返回:
            raw_hidden:  [B, 1024] base_lm norm 输出（连续 hidden）
            fsq_hidden:  [B, 1024] raw_hidden 经 fsq_layer 真实量化后的输出，
                         同时喂给 stop / residual（④）/ lm_to_dit_proj 三路径
            stop_logits: [B, 2]    stop_proj→SiLU→stop_head（作用在 fsq_hidden 上）
        KV cache 在各层 attention 内 in-place 更新（调用方可用 kv_cache.step()
        取下一位置）。
        """
        raw_hidden = self.base_lm.forward_step(input_embed, position_id)
        fsq_hidden = self.fsq_layer(raw_hidden)
        stop_logits = self.stop_head(self.stop_actn(self.stop_proj(fsq_hidden)))
        return {
            "raw_hidden": raw_hidden,
            "fsq_hidden": fsq_hidden,
            "stop_logits": stop_logits,
        }
