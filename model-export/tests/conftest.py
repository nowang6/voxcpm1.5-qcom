"""pytest 共享配置：把仓根加入 sys.path，使 `from vae import ...` 可用。"""

import sys
from collections import namedtuple
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# 蒸馏 DiT 的 91 个裸键，按模型结构独立列出（不读取生产侧常量）：
# 9 个顶层矩阵 + 8 层 × (attn 4 + mlp 3) = 65 个二维权重；7 个顶层 bias + 2 个 cfg bias
# + 8 层 × 2 个 norm + decoder.norm = 26 个一维张量。
_TOP_MATRICES = (
    "in_proj", "cond_proj", "out_proj",
    "time_mlp.linear_1", "time_mlp.linear_2", "delta_time_mlp.linear_1", "delta_time_mlp.linear_2",
)
CFG_MATRICES = ("cfg_mlp.linear_1", "cfg_mlp.linear_2")
_ATTN_PROJS = ("q_proj", "k_proj", "v_proj", "o_proj")
_MLP_PROJS = ("gate_proj", "up_proj", "down_proj")
_LAYER_NORMS = ("input_layernorm", "post_attention_layernorm")

DitKeys = namedtuple("DitKeys", ["base", "cfg", "matrices", "vectors"])


def _dit_keys() -> DitKeys:
    layers = [f"decoder.layers.{i}" for i in range(8)]
    layer_groups = (("self_attn", _ATTN_PROJS), ("mlp", _MLP_PROJS))
    matrices = (
        [f"{m}.weight" for m in _TOP_MATRICES]
        + [f"{m}.weight" for m in CFG_MATRICES]
        + [f"{layer}.{group}.{proj}.weight" for layer in layers for group, projs in layer_groups for proj in projs]
    )
    vectors = (
        [f"{m}.bias" for m in _TOP_MATRICES]
        + [f"{m}.bias" for m in CFG_MATRICES]
        + [f"{layer}.{norm}.weight" for layer in layers for norm in _LAYER_NORMS]
        + ["decoder.norm.weight"]
    )
    assert (len(matrices), len(vectors)) == (65, 26)
    cfg = tuple(k for k in matrices + vectors if k.startswith("cfg_mlp."))
    base = tuple(k for k in matrices + vectors if not k.startswith("cfg_mlp."))
    assert (len(base), len(cfg)) == (87, 4)
    return DitKeys(base, cfg, frozenset(matrices), frozenset(vectors))


@pytest.fixture(scope="session")
def dit_keys() -> DitKeys:
    """蒸馏 DiT 裸键清单：base 87 个 estimator 键、cfg 4 个 cfg_mlp 键、65 个二维 / 26 个一维。"""
    return _dit_keys()
