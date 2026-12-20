"""Base LM 配置，字段取值对齐 VoxCPM1.5 config.json 的 lm_config。

lm_config 关键值：hidden_size=1024, intermediate_size=4096,
num_hidden_layers=24, num_attention_heads=16, num_key_value_heads=2,
rms_norm_eps=1e-5, rope_theta=10000, rope_scaling(type=longrope,
short_factor 与 long_factor 相同各 32 项, original_max_position_embeddings
=32768, max_position_embeddings=32768), use_mup=False, vocab_size=73448。
（与 VoxCPM-0.5B 完全相同。）

与原实现的差异：
- embed_tokens（阶段⑤' Prefill 文本嵌入用）随 vocab_size>0 构建，权重随
  统一管线导出；vocab_size=0 时为 Identity（residual_lm 即此口径）；
- KV cache 静态定长 max_length=8192（对齐 voxcpm.py setup_cache 的
  config.max_length）；
- 附带 fsq_layer 超参（latent_dim=256, scale=9，来自 config.json 的
  scalar_quantization_latent_dim / scalar_quantization_scale）；
- 附带 residual_lm（阶段④）层数（residual_num_hidden_layers=8，来自
  config.json 的 residual_lm_num_layers；其余结构继承 lm_config 深拷贝）。
"""


# config.json lm_config.rope_scaling.short_factor（32 项）。
# 该 checkpoint 的 long_factor 与 short_factor 完全相同，单一来源共享。
from dit.config import ROPE_SHORT_FACTOR
from pydantic import BaseModel

ROPE_LONG_FACTOR: list[float] = ROPE_SHORT_FACTOR


class LmConfig(BaseModel):
    hidden_size: int = 1024
    intermediate_size: int = 4096
    num_hidden_layers: int = 24
    num_attention_heads: int = 16
    num_key_value_heads: int = 2
    rms_norm_eps: float = 1e-5
    rope_theta: float = 10000.0
    rope_short_factor: list[float] = ROPE_SHORT_FACTOR
    rope_long_factor: list[float] = ROPE_LONG_FACTOR  # 本 checkpoint long == short
    max_position_embeddings: int = 32768
    original_max_position_embeddings: int = 32768

    max_length: int = 8192  # KV cache 静态定长（setup_cache 口径）

    # residual_lm（阶段④）：lm_config 深拷贝仅改层数（config.json residual_lm_num_layers）
    residual_num_hidden_layers: int = 8

    # fsq_layer（ScalarQuantizationLayer）超参
    fsq_latent_dim: int = 256
    fsq_scale: int = 9

    use_mup: bool = False  # 残差直连，不乘 scale_depth/sqrt(L)

    # scale_emb（config.json lm_config.scale_emb=12）：use_mup=False 时不生效，
    # Prefill 文本嵌入实际乘 1.0（对齐 voxcpm.py:801-804）；随 GGUF 元数据导出
    scale_emb: int = 12
    # audio_start_token（voxcpm.py:143 硬编码 101）：文本 token 序列尾部拼接，
    # 端侧构建 prefill 输入需要
    audio_start_token: int = 101

    # >0 → MiniCPMModel 构建 nn.Embedding(vocab_size, hidden_size) 并随统一管线
    # 导出（阶段⑤'）；=0 → Identity（residual_lm 口径，checkpoint 亦无该键）
    vocab_size: int = 73448

    @property
    def head_dim(self) -> int:
        """kv_channels=None → hidden_size // num_attention_heads = 64。"""
        return self.hidden_size // self.num_attention_heads
