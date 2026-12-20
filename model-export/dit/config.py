"""DiT（VoxCPMLocDiT）配置，字段取值对齐 VoxCPM1.5 的构造方式（voxcpm.py L168-181）。

原实现用 lm_config 深拷贝后覆写得到 decoder_config：
  hidden_size=1024, intermediate_size=4096, num_attention_heads=16,
  num_hidden_layers=8, kv_channels=None, vocab_size=0；
其余继承 lm_config：num_key_value_heads=2, rms_norm_eps=1e-5,
rope_theta=10000, rope_scaling(short_factor 32 项), use_mup=False。

与原实现的差异：
- 只保留 DiT 前向用到的字段（embed/scale_emb/kv_channels/vocab 等无关项删除）；
- LongRoPE 仅需 short_factor：DiT 序列长度为 1+prefix+T=9，远小于
  original_max_position_embeddings(32768)，且 scaling_factor = sqrt(1+log(1)/log(32768)) = 1，
  即等价于按 short_factor 缩放的标准 RoPE；
- 附带 ODE 采样超参（solve_euler 默认值），供 mock/链路验证统一引用。
"""


from pydantic import BaseModel

# config.json lm_config.rope_scaling.short_factor（与 long_factor 相同，32 项）
ROPE_SHORT_FACTOR: list[float] = [
    1.0004360675811768, 1.0668443441390991, 1.1631425619125366, 1.3025742769241333,
    1.5040205717086792, 1.7941505908966064, 2.2101221084594727, 2.802666664123535,
    3.6389970779418945, 4.804192543029785, 6.39855432510376, 8.527148246765137,
    11.277542114257812, 14.684998512268066, 18.69317054748535, 23.13019371032715,
    27.72362518310547, 32.1606559753418, 36.168827056884766, 39.57627868652344,
    42.32667541503906, 44.45526885986328, 46.04962921142578, 47.21482849121094,
    48.05115509033203, 48.64370346069336, 49.05967712402344, 49.34980392456055,
    49.551246643066406, 49.69068145751953, 49.78697967529297, 49.85338592529297,
]


class DitConfig(BaseModel):
    hidden_size: int = 1024
    intermediate_size: int = 4096
    num_attention_heads: int = 16
    num_hidden_layers: int = 8
    num_key_value_heads: int = 2
    rms_norm_eps: float = 1e-5
    rope_theta: float = 10000.0
    rope_short_factor: list[float] = ROPE_SHORT_FACTOR

    in_channels: int = 64  # 音频 latent 维度（feat_dim）
    patch_size: int = 4    # 单个 patch 的 latent 帧数（160 ms/轮）

    # ODE 采样超参（对齐 UnifiedCFM 参考调用：euler / cfg=2.0 / sway=1.0 / cfg_zero_star）
    n_timesteps: int = 10
    cfg_value: float = 2.0
    sway_sampling_coef: float = 1.0
    use_cfg_zero_star: bool = True
    temperature: float = 1.0

    # CFG 蒸馏：True 时创建 cfg_mlp（w 嵌入），推理走单前向蒸馏求解（CFG 烘焙进
    # 权重，每 patch 前向 20→10 次）。随 model_dump() 进 GGUF 元数据
    # voxcpm_dit_config_use_distill，端侧据此切换求解路径。
    use_distill: bool = False

    @property
    def head_dim(self) -> int:
        """kv_channels=None → hidden_size // num_attention_heads = 64。"""
        return self.hidden_size // self.num_attention_heads
