"""Feature Encoder（VoxCPMLocEnc）配置，字段对齐 VoxCPM-0.5B voxcpm.py L156-162。

原实现用 lm_config 深拷贝后覆写得到 encoder_config：
  hidden_size=1024, intermediate_size=4096, num_attention_heads=16,
  num_hidden_layers=4, vocab_size=0；
其余继承 lm_config：num_key_value_heads=2, rms_norm_eps=1e-5,
rope_theta=10000, rope_scaling(short_factor 32 项), use_mup=False。

与 dit 侧 decoder_config 完全同构（同一套 4 层非因果 MiniCPMModel），
因此本仓实现直接复用 dit.minicpm.MiniCPMModel + DitConfig，本配置
仅用于 GGUF 元数据（voxcpm_enc_config_*，便于端侧自包含重算 RoPE）。
"""


from dit.config import ROPE_SHORT_FACTOR
from pydantic import BaseModel


class EncConfig(BaseModel):
    hidden_size: int = 1024
    intermediate_size: int = 4096
    num_attention_heads: int = 16
    num_hidden_layers: int = 4
    num_key_value_heads: int = 2
    rms_norm_eps: float = 1e-5
    rope_theta: float = 10000.0
    rope_short_factor: list[float] = ROPE_SHORT_FACTOR

    in_dim: int = 64  # feat_dim：音频 latent 维度（feat_encoder.in_proj 输入）

    @property
    def head_dim(self) -> int:
        """kv_channels=None → hidden_size // num_attention_heads = 64。"""
        return self.hidden_size // self.num_attention_heads
