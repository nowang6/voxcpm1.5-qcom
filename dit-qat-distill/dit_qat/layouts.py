"""六种 DiT 二维权重布局（dit-qat-distill/README.md §2）及目标类型规则。

表内只计 DiT 的 65 个二维权重（9 个顶层矩阵 + 8 层 × 7）。26 个一维张量和 9 个顶层矩阵
（输入、条件、输出三个投影及 time / delta_time / cfg 三个 MLP）始终 F16，不参与布局。

| 组别 | 第 0 层 SwiGLU ×3 | 第 1～7 层 SwiGLU ×21 | Q/K/V/O ×32 | F16 / Q8 / Q4 |
|---|---|---|---|---|
| F 全浮点 DiT 基线 | F16 | F16 | F16 | 65 / 0 / 0 |
| P 当前 DiT 策略   | F16 | Q8  | F16 | 44 / 21 / 0 |
| M 全部 SwiGLU Q8  | Q8  | Q8  | F16 | 41 / 24 / 0 |
| A 全部 decoder Q8 | Q8  | Q8  | Q8  | 9 / 56 / 0 |
| B 保护首层 MLP    | Q8  | Q4  | Q8  | 9 / 35 / 21 |
| C 全部 SwiGLU Q4  | Q4  | Q4  | Q8  | 9 / 32 / 24 |

布局 P 即默认量化版 q4_0.gguf 的 DiT 部分（quantize.cpp 的 is_dit_swiglu_mlp_weight 规则）。
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from .fakequant import TARGETS
from .model import iter_2d_weights

# 每行依次为第 0 层 MLP、后续层 MLP、全部注意力矩阵。
_RULES = json.loads((Path(__file__).resolve().parents[2] / "config/dit_layouts.json").read_text())
LAYOUTS = tuple(_RULES)
TOP_LEVEL = (
    "in_proj",
    "cond_proj",
    "out_proj",
    "time_mlp.linear_1",
    "time_mlp.linear_2",
    "delta_time_mlp.linear_1",
    "delta_time_mlp.linear_2",
    "cfg_mlp.linear_1",
    "cfg_mlp.linear_2",
)
ATTN = ("q_proj", "k_proj", "v_proj", "o_proj")
MLP = ("gate_proj", "up_proj", "down_proj")
_LAYER_RE = re.compile(r"^decoder\.layers\.(\d+)\.(self_attn|mlp)\.([a-z]+_proj)$")


def _check_layout(layout: str) -> None:
    if layout not in LAYOUTS:
        raise ValueError(f"未知布局 {layout!r}，可选 {LAYOUTS}")


def target_names(n: int) -> list[str]:
    """n 层模型的全部二维权重 state_dict 键（含 .weight），顶层在前、逐层 attn 后 mlp。"""
    names = [f"{k}.weight" for k in TOP_LEVEL]
    for i in range(n):
        names += [f"decoder.layers.{i}.self_attn.{p}.weight" for p in ATTN]
        names += [f"decoder.layers.{i}.mlp.{p}.weight" for p in MLP]
    return names


def target_for(name: str, layout: str) -> str:
    """单个二维权重（不带 .weight）在布局下的目标类型。"""
    _check_layout(layout)
    if name in TOP_LEVEL:
        return "f16"
    m = _LAYER_RE.match(name)
    if m is None:
        raise ValueError(f"非二维目标张量名 {name!r}")
    layer, group, _ = m.groups()
    mlp0, mlpn, attn = _RULES[layout]
    return (attn if group == "self_attn" else mlp0 if int(layer) == 0 else mlpn).lower()


def build_targets(n: int, layout: str) -> dict[str, str]:
    """{state_dict 键: 目标类型}，覆盖 n 层模型全部二维权重。"""
    return {name: target_for(name.removesuffix(".weight"), layout) for name in target_names(n)}


def validate_targets(targets: dict[str, str], n: int) -> None:
    names = target_names(n)
    if set(targets) != set(names):
        missing, extra = sorted(set(names) - set(targets)), sorted(set(targets) - set(names))
        raise ValueError(f"目标键集与 {n} 层模型不符：缺 {missing}，多 {extra}")
    for key, value in targets.items():
        if value not in TARGETS:
            raise ValueError(f"{key} 目标类型 {value!r} 无效")
        if key.removesuffix(".weight") in TOP_LEVEL and value != "f16":
            raise ValueError(f"顶层矩阵 {key} 须为 f16，实得 {value}")


def counts(targets: dict[str, str]) -> dict[str, int]:
    out = dict.fromkeys(TARGETS, 0)
    for v in targets.values():
        out[v] += 1
    return out


def trainable_names(targets: dict[str, str]) -> list[str]:
    """Q8 / Q4 目标（学生只更新这些矩阵）。"""
    return sorted(k for k, v in targets.items() if v != "f16")


def check_against_model(estimator, targets: dict[str, str]) -> None:
    have = {f"{k}.weight" for k in iter_2d_weights(estimator)}
    if have != set(targets):
        missing, extra = sorted(have - set(targets)), sorted(set(targets) - have)
        raise ValueError(f"模型二维权重与目标键集不符：缺 {missing}，多 {extra}")


EXPECTED_COUNTS = {
    layout: tuple(hist[t] for t in ("f16", "q8_0", "q4_0"))
    for layout in LAYOUTS
    for hist in [counts(build_targets(8, layout))]
}


def expected_counts(layout: str) -> tuple[int, int, int]:
    _check_layout(layout)
    return EXPECTED_COUNTS[layout]


def describe(targets: dict[str, str]) -> str:
    c = counts(targets)
    return f"F16={c['f16']} Q8_0={c['q8_0']} Q4_0={c['q4_0']}"
