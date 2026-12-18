"""MiniCPM Transformer 非因果前向子集，逻辑对齐 VoxCPM-0.5B minicpm4/model.py。

仅保留 DiT 前向所需：RMSNorm / LongRoPE(short_factor) / Attention(SDPA, enable_gqa)
/ MLP / DecoderLayer / Model 的 forward 全序列路径。

与原实现的差异：
- 去掉 forward_step / KV cache / embed_tokens（DiT 不需要）；
- 去掉 use_mup 分支（lm_config.use_mup=False，残差直连）；
- MiniCPMRMSNorm 去掉 debug print（原 model.py L38-40）；
- MiniCPMLongRoPE 只保留 short_factor 路径并预计算 cos/sin 缓存
  （scaling_factor=1.0，见 dit/config.py 说明），逐位置数值与原实现一致；
- Model.forward 只返回 hidden（原实现还返回每层 KV，DiT 场景不使用）。
"""

import torch
from torch import nn

from .config import DitConfig


def rms_layernorm(hidden: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """与原实现一致：fp32 算 variance，rsqrt 后回原 dtype，再乘 weight。"""
    old_dtype = hidden.dtype
    variance = hidden.to(torch.float32).pow(2).mean(dim=-1, keepdim=True)
    hidden = (hidden * torch.rsqrt(variance + eps)).to(old_dtype)
    return hidden * weight


class MiniCPMRMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return rms_layernorm(hidden_states, self.weight, self.variance_epsilon)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """fp32 计算再回原 dtype，与原实现逐位一致。

    cos/sin: [seq_len, head_dim]，广播到 [B, H, T, D]。
    """
    orig_dtype = q.dtype
    q = q.to(torch.float32)
    k = k.to(torch.float32)
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed.to(orig_dtype), k_embed.to(orig_dtype)


class MiniCPMLongRoPE(nn.Module):
    """short_factor 缩放的标准 RoPE，cos/sin 以 buffer 预计算（fp32）。

    原实现对 ≤32768 的序列走 short_factor 分支且 scaling_factor=1.0；
    每个位置的 cos/sin 只依赖位置本身，与缓存长度无关。
    """

    def __init__(self, config: DitConfig, max_seq_len: int = 4096):
        super().__init__()
        dim = config.head_dim
        inv_freq = 1.0 / (config.rope_theta ** (torch.arange(0, dim, 2).float() / dim))
        t = torch.arange(max_seq_len, dtype=torch.float32)
        ext_factors = torch.tensor(config.rope_short_factor, dtype=torch.float32)
        freqs = torch.outer(t, 1.0 / ext_factors) * inv_freq
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos_cached", emb.cos(), persistent=False)
        self.register_buffer("sin_cached", emb.sin(), persistent=False)

    def forward(self, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """position_ids: [seq_len] → cos/sin: [seq_len, head_dim]"""
        return self.cos_cached[position_ids], self.sin_cached[position_ids]


class MiniCPMAttention(nn.Module):
    def __init__(self, config: DitConfig):
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.head_dim = config.head_dim
        self.num_key_value_heads = config.num_key_value_heads

        self.q_proj = nn.Linear(config.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, self.num_key_value_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, self.num_key_value_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, config.hidden_size, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_emb: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        bsz, q_len, _ = hidden_states.size()

        query_states = self.q_proj(hidden_states)
        key_states = self.k_proj(hidden_states)
        value_states = self.v_proj(hidden_states)

        query_states = query_states.view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        key_states = key_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        value_states = value_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)

        cos, sin = position_emb
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        # 与原实现相同的 contiguous + SDPA(enable_gqa) 调用顺序
        query_states = query_states.contiguous()
        key_states = key_states.contiguous()
        value_states = value_states.contiguous()
        attn_output = torch.nn.functional.scaled_dot_product_attention(
            query_states,
            key_states,
            value_states,
            is_causal=False,
            enable_gqa=True,
        )

        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.reshape(bsz, q_len, self.num_heads * self.head_dim)
        return self.o_proj(attn_output)


class MiniCPMMLP(nn.Module):
    def __init__(self, config: DitConfig):
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)
        self.act_fn = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class MiniCPMDecoderLayer(nn.Module):
    """use_mup=False → 残差直连（无 scale_depth/sqrt(L) 缩放）。"""

    def __init__(self, config: DitConfig):
        super().__init__()
        self.self_attn = MiniCPMAttention(config)
        self.mlp = MiniCPMMLP(config)
        self.input_layernorm = MiniCPMRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = MiniCPMRMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_emb: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.self_attn(hidden_states, position_emb)
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states
        return hidden_states


class MiniCPMModel(nn.Module):
    """非因果全序列 Transformer（DiT 骨干）：layers + 末层 norm。"""

    def __init__(self, config: DitConfig):
        super().__init__()
        self.layers = nn.ModuleList(
            [MiniCPMDecoderLayer(config) for _ in range(config.num_hidden_layers)]
        )
        self.norm = MiniCPMRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rope_emb = MiniCPMLongRoPE(config)

    def forward(self, inputs_embeds: torch.Tensor) -> torch.Tensor:
        """inputs_embeds: [B, T, H] → hidden: [B, T, H]（is_causal=False）"""
        position_ids = torch.arange(0, inputs_embeds.size(1), dtype=torch.long, device=inputs_embeds.device)
        position_emb = self.rope_emb(position_ids)

        hidden_states = inputs_embeds
        for decoder_layer in self.layers:
            hidden_states = decoder_layer(hidden_states, position_emb)
        return self.norm(hidden_states)
