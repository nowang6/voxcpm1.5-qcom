"""训练目标：E(e)、单步速度场损失 Lv 与多步轨迹损失 Ltraj（dit-qat-distill/README.md §3）。"""

from __future__ import annotations

import torch

from .env import W
from .solver import rollout_window

# 轨迹窗口集合 {2@0, 2@4, 2@8, 4@0, 4@6, 10@0}（README §0.3），start:length 逗号分隔。
DEFAULT_WINDOWS = "2:0,2:4,2:8,4:0,4:6,10:0"


def windows_from_spec(spec: str) -> list[tuple[int, int]]:
    """把 "length:start,..." 解析为 [(start, length)]，校验不超出 10 步网格。"""
    out = []
    for item in spec.split(","):
        length, start = item.split(":")
        if int(length) <= 0 or int(start) < 0 or int(start) + int(length) > 10:
            raise ValueError(f"非法窗口 {item!r}（网格 10 步）")
        out.append((int(start), int(length)))
    if not out:
        raise ValueError("窗口集合为空")
    return out


def error_terms(e: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """逐样本的 Σ mask·e² 与 64·Σ mask。e (B,64,T)，mask (B,1,T)。返回 (num (B,), den (B,))。"""
    num = (e.pow(2) * mask).sum(dim=(1, 2))
    den = e.shape[1] * mask.sum(dim=(1, 2))
    return num, den


def field_error_per_sample(e: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """每个样本的 E(e) = Σ mask·e² / (64·Σ mask)。空掩码样本为 NaN；返回 (per (B,), valid (B,))。"""
    num, den = error_terms(e, mask)
    valid = den > 0
    per = torch.where(valid, num / den.clamp(min=1), torch.full_like(num, torch.nan))
    return per, valid


def field_error(e: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, int]:
    """整个批次上的 E(e) = Σ_{有效样本} mask·e² / (64·Σ_{有效样本} mask)。

    定义与 cfg-distill compute_cfg_distill_loss 的归约相同（mean_C 后按 mask 加权求和 / Σmask），
    浮点结合序不同；空掩码样本被跳过并计数而非静默贡献 0。返回 (loss, n_skipped)。
    """
    num, den = error_terms(e, mask)
    valid = den > 0
    n_skipped = int((~valid).sum())
    if not bool(valid.any()):
        return e.sum() * 0.0, n_skipped  # 全空：保留计算图的 0 损失
    return num[valid].sum() / den[valid].sum(), n_skipped


def sample_tz(batch_size: int, generator: torch.Generator, device) -> tuple[torch.Tensor, torch.Tensor]:
    """均匀 t 与标准高斯噪声 z，在 CPU 上生成后搬设备，保证跨设备可复现。"""
    t = torch.rand(batch_size, generator=generator).to(device)
    z = torch.randn(batch_size, 64, 4, generator=generator).to(device)
    return t, z


def interpolate(x1: torch.Tensor, t: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    """x(t) = (1−t)·x1 + t·z（与 cfg-distill 同序）。"""
    return (1 - t.view(-1, 1, 1)) * x1 + t.view(-1, 1, 1) * z


def velocity(
    estimator, x: torch.Tensor, mu: torch.Tensor, t: torch.Tensor, cond: torch.Tensor, *, w: float = W
) -> torch.Tensor:
    """单次蒸馏前向：dt 嵌入为零，w 烘焙。"""
    dt = torch.zeros_like(t)
    wt = torch.full_like(t, float(w))
    return estimator(x, mu, t, cond, dt, wt)


def single_step_loss(
    teacher, student, batch, t: torch.Tensor, z: torch.Tensor, *, w: float = W
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Lv = E(S(x_t, t) − D(x_t, t))，教师无梯度。返回 (loss, v_student, v_teacher, n_skipped)。"""
    x_t = interpolate(batch.x1, t, z)
    with torch.no_grad():
        v_d = velocity(teacher, x_t, batch.mu, t, batch.cond, w=w)
    v_s = velocity(student, x_t, batch.mu, t, batch.cond, w=w)
    loss, n_skipped = field_error(v_s - v_d, batch.mask)
    return loss, v_s, v_d, n_skipped


def trajectory_loss(
    teacher_traj: list[torch.Tensor],
    student,
    batch,
    start: int,
    length: int,
    *,
    w: float = W,
    t_span: torch.Tensor | None = None,
    checkpoint_fn=None,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """从教师轨迹 teacher_traj[start] 起展开 length 步，学生递推不重置。

    Ltraj = 各步 E(x_S − x_D) 的均值。返回 (loss, per_step (length,), n_skipped)。
    """
    traj_s = rollout_window(
        student,
        teacher_traj[start],
        batch.mu,
        batch.cond,
        start,
        length,
        w=w,
        t_span=t_span,
        checkpoint_fn=checkpoint_fn,
    )
    per_step, skipped = [], 0
    for k in range(1, length + 1):
        e, n = field_error(traj_s[k] - teacher_traj[start + k], batch.mask)
        per_step.append(e)
        skipped += n
    stacked = torch.stack(per_step)
    return stacked.mean(), stacked.detach(), skipped


def t_grid_losses(teacher, student, batch, z: torch.Tensor, t_grid, *, w: float = W) -> dict[float, float]:
    """开发集诊断：固定 z，在 t 网格各点上的 Lv（无梯度）。"""
    out = {}
    with torch.no_grad():
        for t_val in t_grid:
            t = torch.full((batch.batch_size,), float(t_val), device=batch.mu.device)
            x_t = interpolate(batch.x1, t, z)
            v_d = velocity(teacher, x_t, batch.mu, t, batch.cond, w=w)
            v_s = velocity(student, x_t, batch.mu, t, batch.cond, w=w)
            out[float(t_val)] = float(field_error(v_s - v_d, batch.mask)[0])
    return out


def masked_t_bucket_losses(
    teacher, student, batch, t: torch.Tensor, z: torch.Tensor, *, w: float = W, edges=(0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
) -> dict[str, float]:
    """按 t 分桶的逐样本 Lv（报告用，无梯度）。"""
    x_t = interpolate(batch.x1, t, z)
    with torch.no_grad():
        v_d = velocity(teacher, x_t, batch.mu, t, batch.cond, w=w)
        v_s = velocity(student, x_t, batch.mu, t, batch.cond, w=w)
    per, valid = field_error_per_sample(v_s - v_d, batch.mask)
    per, valid, t = per.cpu(), valid.cpu(), t.cpu()
    out = {}
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        sel = valid & (t >= lo) & ((t < hi) if hi < 1.0 else (t <= hi))
        if bool(sel.any()):
            out[f"{lo:.1f}-{hi:.1f}"] = float(per[sel].mean())
    return out
