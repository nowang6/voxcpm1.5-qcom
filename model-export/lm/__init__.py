"""Base/Residual LM（base_lm + fsq_layer + stop 头 / residual_lm + dit_proj）单步解码独立实现。

导出范围为阶段③④：增量推理（KV cache）单步前向，逻辑对齐
VoxCPM-0.5B 的 minicpm4/model.py forward_step 路径 + fsq_layer
（ScalarQuantizationLayer）+ stop_proj/stop_actn/stop_head（③），以及
residual_lm.forward_step + lm_to_dit_proj/res_to_dit_proj 的 mu 拼接（④）。

- base_lm：24 层 MiniCPMDecoderLayer（hidden 1024、16 q 头 / 2 KV 头、
  head_dim 64、LongRoPE short_factor、use_mup=False 残差直连）；
- residual_lm：6 层 MiniCPMDecoderLayer（lm_config 深拷贝仅改层数，
  embed_tokens=Identity），KV cache 独立于③（[2,6,B,2,4096,64]）；
- fsq_layer：in_proj(1024→256)→tanh→round(·×9)/9→out_proj(256→1024)，
  推理走真实量化分支，与 base_lm 作为一个整体导出；
- stop 头：stop_proj→SiLU→stop_head(→2 类)，作用在 **fsq 量化后** 的
  hidden 上（对齐 voxcpm.py AR 循环的调用口径）；
- mu 拼接（④）：lm_to_dit_proj(fsq_lm_hidden) + res_to_dit_proj(residual_hidden)，
  供阶段② DiT 作为条件向量；
- KV cache：静态定长 buffer [2, L, B, nkv, max_len, head_dim]，in-place
  scatter 到 position_id，对全槽位做带 mask 的 SDPA（enable_gqa）。
"""

from .cache import StaticKVCache
from .config import LmConfig
from .fsq import ScalarQuantizationLayer
from .lm import BaseLMStep
from .prefill import PrefillResult, PromptPrefill, build_prefill_inputs
from .residual import ResidualLMStep

__all__ = [
    "LmConfig",
    "BaseLMStep",
    "ResidualLMStep",
    "ScalarQuantizationLayer",
    "StaticKVCache",
    "PromptPrefill",
    "PrefillResult",
    "build_prefill_inputs",
]
