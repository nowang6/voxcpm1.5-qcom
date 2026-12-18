"""MiniCPM 单步解码（forward_step + 静态 KV cache）与 Prefill 全序列
因果前向（forward）子集，逻辑逐行对齐 VoxCPM-0.5B minicpm4/model.py。

与 dit/minicpm.py（非因果全序列路径）的差异：
- 增加 forward_step 单步路径：q/k/v proj → RoPE → in-place scatter 写入
  静态 cache → 全槽位 bool mask SDPA（enable_gqa）→ o_proj；
- 增加 forward 全序列路径（阶段⑤' Prefill）：position_ids=arange(T) →
  SDPA(is_causal=True, enable_gqa) → 返回 (hidden, 每层 (k,v) 列表，k/v
  已含 RoPE) 供 StaticKVCache.fill_caches 灌装（逐行对齐 model.py
  L144-183 / L264-300 / L370-404，仅支持 use_mup=False）；
- LongRoPE 保留完整 longrope 规则（short/long factor 选择 +
  scaling_factor），本配置 max_position_embeddings=32768 ≤ original
  走 short_factor 且 scaling_factor=1.0，与原实现逐位一致；
- 预计算 cos/sin 缓存截到 max_length（4096）：每个位置的 cos/sin 只依赖
  位置本身，截短不影响索引值（Prefill T ≤ max_length 断言保证）；
- embed_tokens 随 vocab_size>0 构建（base_lm 用，Prefill 文本嵌入），
  vocab_size=0 时为 Identity（residual_lm 口径，无该权重）；
- MiniCPMRMSNorm 无 debug print（原 model.py L38-40 已略）。

数值关键函数（rms_layernorm / rotate_half / apply_rotary_pos_emb）直接
复用 dit/minicpm.py 中已对拍验证（max|Δ|=0）的实现，保持单一来源。
"""

import math

import torch
from dit.minicpm import apply_rotary_pos_emb, rms_layernorm
from torch import nn

from .cache import StaticKVCache
from .config import LmConfig


class MiniCPMRMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return rms_layernorm(hidden_states, self.weight, self.variance_epsilon)


class MiniCPMLongRoPE(nn.Module):
    """longrope 规则的 RoPE，cos/sin 以非持久 buffer 预计算（fp32）。

    与原实现（model.py L68-124）一致：seq_len > original 用 long_factor，
    否则 short_factor；cos/sin 再乘 scaling_factor（本配置恒 1.0）。
    """

    def __init__(self, config: LmConfig, max_seq_len: int | None = None):
        super().__init__()
        self.config = config
        dim = config.head_dim
        self.base = config.rope_theta
        self.max_position_embeddings = config.max_position_embeddings

        scale = self.max_position_embeddings / config.original_max_position_embeddings
        self.scaling_factor = math.sqrt(1 + math.log(scale) / math.log(config.original_max_position_embeddings))
        inv_freq = 1.0 / (self.base ** (torch.arange(0, dim, 2).float() / dim))

        seq_len = max_seq_len or config.max_position_embeddings
        t = torch.arange(seq_len, dtype=inv_freq.dtype)

        if seq_len > config.original_max_position_embeddings:
            ext_factors = torch.tensor(config.rope_long_factor, dtype=torch.float32)
        else:
            ext_factors = torch.tensor(config.rope_short_factor, dtype=torch.float32)

        freqs = torch.outer(t, 1.0 / ext_factors) * inv_freq
        emb = torch.cat((freqs, freqs), dim=-1)

        # register_buffer(persistent=False)：cos/sin 不进 state_dict / GGUF，
        # 端侧由 rope_theta + rope_short_factor 重算（与 DiT 同一口径）
        self.register_buffer("cos_cached", emb.cos() * self.scaling_factor, persistent=False)
        self.register_buffer("sin_cached", emb.sin() * self.scaling_factor, persistent=False)

    def forward(self, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """position_ids: [seq_len] → cos/sin: [seq_len, head_dim]"""
        return self.cos_cached[position_ids], self.sin_cached[position_ids]


class MiniCPMAttention(nn.Module):
    def __init__(self, config: LmConfig):
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.head_dim = config.head_dim
        self.num_key_value_heads = config.num_key_value_heads

        self.q_proj = nn.Linear(config.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, self.num_key_value_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, self.num_key_value_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, config.hidden_size, bias=False)

    def forward_step(
        self,
        hidden_states: torch.Tensor,
        position_emb: tuple[torch.Tensor, torch.Tensor],
        position_id: torch.Tensor,
        kv_cache: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        """单 token attention：写入 cache 后对全槽位做 mask SDPA（enable_gqa）。

        逐行对齐原实现 model.py L188-235（含 MPS contiguous workaround）。
        """
        bsz, _ = hidden_states.size()

        query_states = self.q_proj(hidden_states)
        key_states = self.k_proj(hidden_states)
        value_states = self.v_proj(hidden_states)

        query_states = query_states.view(bsz, 1, self.num_heads, self.head_dim).transpose(1, 2)
        key_states = key_states.view(bsz, 1, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        value_states = value_states.view(bsz, 1, self.num_key_value_heads, self.head_dim).transpose(1, 2)

        if position_emb is not None:
            cos, sin = position_emb
            query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        key_cache, value_cache = kv_cache

        key_cache[:, :, position_id, :] = key_states
        value_cache[:, :, position_id, :] = value_states

        # Use an explicit broadcastable mask shape for SDPA. A 1D mask can
        # trigger a CPU-side dimension bug in some PyTorch versions.
        attn_mask = (torch.arange(key_cache.size(2), device=key_cache.device) <= position_id).view(1, 1, 1, -1)

        # ref: https://github.com/pytorch/pytorch/issues/163597
        # there is a bug in MPS for non-contiguous tensors, so we need to make them contiguous
        query_states = query_states.contiguous()
        key_cache = key_cache.contiguous()
        value_cache = value_cache.contiguous()
        attn_output = torch.nn.functional.scaled_dot_product_attention(
            query_states,
            key_cache,
            value_cache,
            attn_mask=attn_mask,
            enable_gqa=True,
        )

        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.reshape(bsz, self.num_heads * self.head_dim)
        attn_output = self.o_proj(attn_output)

        return attn_output

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_emb: tuple[torch.Tensor, torch.Tensor],
        is_causal: bool,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """全序列因果 attention（Prefill）：返回 (attn_out, (k, v))，k/v 已含 RoPE。

        逐行对齐原实现 model.py L144-183。
        """
        bsz, q_len, _ = hidden_states.size()

        query_states = self.q_proj(hidden_states)
        key_states = self.k_proj(hidden_states)
        value_states = self.v_proj(hidden_states)

        query_states = query_states.view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        key_states = key_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        value_states = value_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)

        if position_emb is not None:
            cos, sin = position_emb
            query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        # ref: https://github.com/pytorch/pytorch/issues/163597
        # there is a bug in MPS for non-contiguous tensors, so we need to make them contiguous
        query_states = query_states.contiguous()
        key_states = key_states.contiguous()
        value_states = value_states.contiguous()
        attn_output = torch.nn.functional.scaled_dot_product_attention(
            query_states,
            key_states,
            value_states,
            is_causal=is_causal,
            enable_gqa=True,
        )

        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.reshape(bsz, q_len, self.num_heads * self.head_dim)
        attn_output = self.o_proj(attn_output)

        past_key_value = (key_states, value_states)
        return attn_output, past_key_value


class MiniCPMMLP(nn.Module):
    def __init__(self, config: LmConfig):
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)
        self.act_fn = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class MiniCPMDecoderLayer(nn.Module):
    """use_mup=False → 残差直连（无 scale_depth/sqrt(L) 缩放）。"""

    def __init__(self, config: LmConfig):
        super().__init__()
        self.self_attn = MiniCPMAttention(config)
        self.mlp = MiniCPMMLP(config)
        self.input_layernorm = MiniCPMRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = MiniCPMRMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward_step(
        self,
        hidden_states: torch.Tensor,
        position_emb: tuple[torch.Tensor, torch.Tensor],
        position_id: torch.Tensor,
        kv_cache: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        # Self Attention
        hidden_states = self.self_attn.forward_step(
            hidden_states=hidden_states,
            position_emb=position_emb,
            position_id=position_id,
            kv_cache=kv_cache,
        )

        hidden_states = residual + hidden_states

        # Fully Connected
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)

        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states

        return hidden_states

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_emb: tuple[torch.Tensor, torch.Tensor],
        is_causal: bool,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """全序列前向（Prefill）。use_mup=False → 残差直连（无 scale_depth 缩放）。

        逐行对齐原实现 model.py L264-300。
        """
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        # Self Attention
        hidden_states, present_key_value = self.self_attn(
            hidden_states=hidden_states,
            position_emb=position_emb,
            is_causal=is_causal,
        )

        hidden_states = residual + hidden_states

        # Fully Connected
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)

        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states

        return hidden_states, present_key_value


class MiniCPMModel(nn.Module):
    """因果 Transformer 骨干：embed_tokens（可选）+ layers + 末层 norm + 静态 KV cache。

    逐行对齐原实现 MiniCPMModel（model.py L337-454）的 forward（Prefill 全序列）
    / forward_step（单步）/ setup_cache 路径。
    """

    def __init__(self, config: LmConfig):
        super().__init__()
        self.config = config

        if config.vocab_size > 0:
            self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        else:
            self.embed_tokens = nn.Identity()

        self.layers = nn.ModuleList(
            [MiniCPMDecoderLayer(config) for _ in range(config.num_hidden_layers)]
        )
        self.norm = MiniCPMRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rope_emb = MiniCPMLongRoPE(config, max_seq_len=config.max_length)

        self.kv_cache: StaticKVCache | None = None

    def setup_cache(
        self,
        batch_size: int,
        max_length: int | None = None,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ):
        self.kv_cache = StaticKVCache(
            num_layers=self.config.num_hidden_layers,
            num_kv_heads=self.config.num_key_value_heads,
            dim_kv_head=self.config.head_dim,
            batch_size=batch_size,
            device=device,
            dtype=dtype,
            max_length=max_length or self.config.max_length,
        )

    def forward_step(
        self,
        inputs_embeds: torch.Tensor,
        position_id: torch.Tensor,
    ) -> torch.Tensor:
        """单步前向：input_embed [B, H] + position_id [1] → hidden [B, H]。

        KV cache 必须已 setup；写入发生在每层 attention 内部（in-place）。
        """
        assert self.kv_cache is not None, "KV cache is not setup"

        if self.rope_emb is not None:
            position_emb = self.rope_emb(position_id)
        else:
            position_emb = None
        hidden_states = inputs_embeds

        for i, decoder_layer in enumerate(self.layers):
            hidden_states = decoder_layer.forward_step(
                hidden_states,
                position_emb,
                position_id,
                self.kv_cache.get_layer_cache(i),
            )

        hidden_states = self.norm(hidden_states)
        return hidden_states

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        is_causal: bool = True,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
        """全序列前向（Prefill）：inputs_embeds [B,T,H] → (hidden [B,T,H], kv_list)。

        position_ids = arange(T)（≤ max_length，RoPE 缓存已预计算）；kv_list 为
        每层 (k, v)（[B, nkv, T, head_dim]，已含 RoPE），供
        StaticKVCache.fill_caches 灌装。逐行对齐原实现 model.py L370-404。
        """
        assert inputs_embeds.size(1) <= self.config.max_length, (
            f"prefill 序列长 {inputs_embeds.size(1)} 超过 KV cache 容量 {self.config.max_length}"
        )
        assert not self.config.use_mup, "全序列 forward 仅支持 use_mup=False（与本 checkpoint 一致）"

        if self.rope_emb is not None:
            position_ids = torch.arange(0, inputs_embeds.size(1), dtype=torch.long, device=inputs_embeds.device)
            position_emb = self.rope_emb(position_ids)
        else:
            position_emb = None
        hidden_states = inputs_embeds

        next_decoder_cache = []

        for decoder_layer in self.layers:
            hidden_states, this_cache = decoder_layer(
                hidden_states,
                position_emb,
                is_causal,
            )
            next_decoder_cache.append(this_cache)
        hidden_states = self.norm(hidden_states)
        return hidden_states, next_decoder_cache
