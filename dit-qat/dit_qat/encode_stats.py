"""Q8_0 / Q4_0 编码与块尺度相对参考权重的变化统计（docs/training-P-lr1e-6-degradation.md §3.5）。

对同一矩阵的两个 FP32 主权重分别模拟导出 F16 舍入、按参考规则编码、用落盘 F16 尺度反量化，按相同位置比较：
整数编码 q 是否改变、存储尺度 d 是否改变、反量化值是否改变、q 不变但值改变、块内至少一个 q 改变。
比例只描述变化范围，不衡量误差幅度。
"""

from __future__ import annotations

import torch

from .fakequant import QK, dequantize_q4_0, dequantize_q8_0, quantize_q4_0, quantize_q8_0

STAT_KEYS = ("q_changed", "d_changed", "dequant_changed", "dequant_changed_q_same", "block_any_q_changed")


@torch.no_grad()
def encode_change(w_ref: torch.Tensor, w: torch.Tensor, target: str) -> dict[str, float]:
    """两个同形二维权重的五项变化比例。"""
    if w_ref.shape != w.shape:
        raise ValueError(f"形状不一致：{tuple(w_ref.shape)} vs {tuple(w.shape)}")
    if target not in ("q8_0", "q4_0"):
        raise ValueError(f"只支持 q8_0 / q4_0，实得 {target!r}")
    quant, deq, code = (
        (quantize_q8_0, dequantize_q8_0, lambda blk: blk.q)
        if target == "q8_0"
        else (quantize_q4_0, dequantize_q4_0, lambda blk: blk.nibbles)
    )
    a, b = quant(w_ref.float()), quant(w.float())
    q_changed = code(a) != code(b)
    dq_changed = deq(a) != deq(b)
    n, blocks = w.numel(), w.numel() // QK
    return {
        "q_changed": float(q_changed.sum()) / n,
        "d_changed": float((a.d_bits != b.d_bits).sum()) / blocks,
        "dequant_changed": float(dq_changed.sum()) / n,
        "dequant_changed_q_same": float((dq_changed & ~q_changed).sum()) / n,
        "block_any_q_changed": float(q_changed.reshape(-1, QK).any(1).sum()) / blocks,
    }


@torch.no_grad()
def trainable_encode_stats(student, ref: dict[str, torch.Tensor], targets: dict[str, str]) -> dict:
    """全部 Q8 / Q4 目标矩阵的五项统计：按元素数加权汇总，另给出 d_changed 的逐矩阵值。"""
    from .model import iter_2d_weights

    totals = dict.fromkeys(STAT_KEYS, 0.0)
    n_total, per_matrix = 0, {}
    for name, module in iter_2d_weights(student).items():
        key = f"{name}.weight"
        if targets[key] == "f16" or key not in ref:
            continue
        w = module.weight.detach()
        stats = encode_change(ref[key].to(w.device), w, targets[key])
        n = w.numel()
        for k in STAT_KEYS:
            totals[k] += stats[k] * n
        n_total += n
        per_matrix[name] = {k: stats[k] for k in ("q_changed", "d_changed")}
    if n_total == 0:
        return {"n_elements": 0, **dict.fromkeys(STAT_KEYS, 0.0), "per_matrix": {}}
    return {"n_elements": n_total, **{k: v / n_total for k, v in totals.items()}, "per_matrix": per_matrix}


__all__ = ["STAT_KEYS", "encode_change", "trainable_encode_stats"]
