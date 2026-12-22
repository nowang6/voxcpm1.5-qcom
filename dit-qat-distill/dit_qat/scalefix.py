"""F1：固定 Q8_0 / Q4_0 块尺度约束（docs/training-P-lr1e-6-degradation.md §5.2 F1）。

对每个 32 元素块记录初始主权重经 F16 舍入后的最大绝对值及首个达到该值的位置：冻结该位置的带符号
主权重（保持初始 FP32 值，其幅值与 F16 极值可差半个 ulp），其余权重在每次优化器更新后夹到
[−max, +max]。Q4_0 还须保持首个 F16 极值的符号，避免更早的异号元素与其并列（Q8_0 为
max|w|/127，Q4_0 为带符号极值/−8），因此存储尺度不变；GGUF 格式与端侧算法不动。
约束同时缩小了可优化空间，结果需结合编码变化率（encode_stats）解释。

names 为 state_dict 键（含 .weight），与 LayoutReport.trainable 一致。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch

from .fakequant import QK, fp16_round, quantize_q4_0, quantize_q8_0


@dataclass(frozen=True)
class BlockScaleConstraint:
    names: list[str]  # state_dict 键（含 .weight）
    target: dict[str, str]
    amax: dict[str, torch.Tensor]  # [R, nb, 1] FP32，F16 可表示
    idx: dict[str, torch.Tensor]  # [R, nb, 1] int64，块内位置
    frozen: dict[str, torch.Tensor]  # [R, nb, 1] FP32，该位置的初始主权重


def _blocks(w: torch.Tensor) -> torch.Tensor:
    rows, inner = w.shape
    if inner % QK:
        raise ValueError(f"内积维 {inner} 不是 {QK} 的倍数")
    return w.reshape(rows, inner // QK, QK)


def initial_d_bits(c: BlockScaleConstraint, name: str) -> torch.Tensor:
    """按参考规则由 amax / frozen 推出的初始落盘尺度位模式 [R, nb]（int16）。"""
    if c.target[name] == "q8_0":
        d = c.amax[name] / 127.0
    else:
        m = torch.where(c.amax[name] > 0, fp16_round(c.frozen[name]), torch.zeros_like(c.frozen[name]))
        d = m / -8.0
    return d.to(torch.float16).view(torch.int16).reshape(d.shape[0], d.shape[1])


@torch.no_grad()
def capture(estimator, names: list[str], targets: dict[str, str]) -> BlockScaleConstraint:
    """从当前主权重记录约束，并自检推出的初始尺度位模式等于直接量化的结果。"""
    sd = estimator.state_dict()
    amax, idx, frozen, target = {}, {}, {}, {}
    for key in names:
        w = sd[key].detach()
        blk16 = _blocks(fp16_round(w))
        i = blk16.abs().argmax(dim=-1, keepdim=True)
        amax[key] = blk16.abs().amax(dim=-1, keepdim=True).cpu()
        idx[key] = i.cpu()
        frozen[key] = _blocks(w).gather(-1, i).cpu()
        target[key] = targets[key]
    c = BlockScaleConstraint(sorted(names), target, amax, idx, frozen)
    for key in names:
        quant = quantize_q8_0 if target[key] == "q8_0" else quantize_q4_0
        if not torch.equal(quant(sd[key].detach()).d_bits.cpu(), initial_d_bits(c, key)):
            raise RuntimeError(f"{key} 的初始尺度自检失败")
    return c


@torch.no_grad()
def project(c: BlockScaleConstraint, estimator) -> dict[str, int]:
    """优化器更新后的投影：其余权重夹到 ±初始极值，冻结位置恢复初始值。返回本次改动的元素数。

    直接写 state_dict 张量（与 Parameter 共享存储），会递增 weight._version 使伪量化缓存失效。
    """
    sd = estimator.state_dict()
    n_clamped = n_restored = 0
    for key in c.names:
        blk = _blocks(sd[key])
        amax, idx, frozen = c.amax[key].to(blk.device), c.idx[key].to(blk.device), c.frozen[key].to(blk.device)
        clamped = torch.clamp(blk, -amax, amax)
        if c.target[key] == "q4_0":
            # FP32 中略小的值舍入后仍可能并列。只将更早的异号并列值退到相邻的 F16。
            earlier = torch.arange(QK, device=blk.device) < idx
            opposite = torch.signbit(clamped) != torch.signbit(frozen)
            tied = fp16_round(clamped).abs() == amax
            prev = torch.nextafter(amax.half(), torch.zeros_like(amax, dtype=torch.float16)).float()
            clamped = torch.where(earlier & opposite & tied, torch.copysign(prev, clamped), clamped)
        n_clamped += int((clamped != blk).sum())
        blk.copy_(clamped)
        n_restored += int((blk.gather(-1, idx) != frozen).sum())
        blk.scatter_(-1, idx, frozen)
    return {"clamped": n_clamped, "restored": n_restored}


@torch.no_grad()
def scale_change_rate(c: BlockScaleConstraint, estimator) -> dict[str, float]:
    """按原始 ggml 规则重新量化，统计存储尺度位模式相对初始值改变的块比例（整体 + 逐矩阵）。"""
    sd = estimator.state_dict()
    per, changed, total = {}, 0, 0
    for key in c.names:
        quant = quantize_q8_0 if c.target[key] == "q8_0" else quantize_q4_0
        now = quant(sd[key].detach()).d_bits.cpu()
        diff = (now != initial_d_bits(c, key)).sum()
        per[key] = float(diff) / now.numel()
        changed += int(diff)
        total += now.numel()
    return {"scale_change_rate": changed / max(1, total), "per_matrix": per, "n_blocks": total}


def save(c: BlockScaleConstraint, path: Path) -> None:
    torch.save(
        {"names": list(c.names), "target": dict(c.target), "amax": c.amax, "idx": c.idx, "frozen": c.frozen}, path
    )


def load(path: Path) -> BlockScaleConstraint:
    d = torch.load(path, map_location="cpu", weights_only=True)
    return BlockScaleConstraint(list(d["names"]), dict(d["target"]), d["amax"], d["idx"], d["frozen"])
