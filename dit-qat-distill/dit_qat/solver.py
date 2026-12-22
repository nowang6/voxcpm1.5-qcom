"""蒸馏求解器：与 model-export 参考实现位级对齐的 10 步 Euler 展开。

镜像 model-export/tools/verify_distill.py:76-97（distill_solver_reference）与 dit/sampler.py:21-29
（make_t_span）：FP32 网格 linspace(1,0,n+1) 经 sway=1 弯曲；每步单次前向，t 取 t_span[step]，
dt 嵌入恒为零，w=2 烘焙；更新 x_next = x − (t − t_next)·v。
assets/mock/references/cfg/k12_single_v1/dit.npz 的 latent_ref
即由该参考在 CPU FP32 逐帧（B=1）生成。
"""

from __future__ import annotations

from collections.abc import Callable

import torch

from .env import N_TIMESTEPS, SWAY, W


def make_t_span(n: int = N_TIMESTEPS, sway: float = SWAY, device="cpu", dtype=torch.float32) -> torch.Tensor:
    t_span = torch.linspace(1, 0, n + 1, device=device, dtype=dtype)
    return t_span + sway * (torch.cos(torch.pi / 2 * t_span) - 1 + t_span)


def make_checkpoint_fn() -> Callable:
    """轨迹阶段每次学生前向包一层非重入 checkpoint；无梯度时等价于直接调用。"""

    def fn(estimator, *args):
        from torch.utils.checkpoint import checkpoint

        return checkpoint(estimator, *args, use_reentrant=False)

    return fn


def _euler(
    estimator,
    x: torch.Tensor,
    mu: torch.Tensor,
    cond: torch.Tensor,
    t_span: torch.Tensor,
    start: int,
    n_steps: int,
    *,
    w: float,
    on_step: Callable | None,
    checkpoint_fn: Callable | None,
) -> list[torch.Tensor]:
    b = mu.shape[0]
    w_t = torch.full((b,), float(w), dtype=x.dtype, device=x.device)
    call = checkpoint_fn if checkpoint_fn is not None else lambda est, *a: est(*a)
    traj = [x]
    for s in range(start, start + n_steps):
        t_in = torch.full((b,), float(t_span[s]), dtype=x.dtype, device=x.device)
        d_in = torch.zeros_like(t_in)
        v = call(estimator, x, mu, t_in, cond, d_in, w_t)
        x = x - (t_span[s] - t_span[s + 1]) * v
        traj.append(x)
        if on_step is not None:
            on_step(s - start + 1, v, x)
    return traj


def rollout(
    estimator,
    mu: torch.Tensor,
    cond: torch.Tensor,
    x_start: torch.Tensor,
    *,
    w: float = W,
    t_span: torch.Tensor | None = None,
    n_steps: int | None = None,
    on_step: Callable | None = None,
    checkpoint_fn: Callable | None = None,
) -> list[torch.Tensor]:
    """从 x_start 起完整展开。返回 [x_0=x_start, x_1, …, x_n]，长度 n+1。"""
    if t_span is None:
        t_span = make_t_span(n_steps or N_TIMESTEPS, device=x_start.device, dtype=x_start.dtype)
    n = len(t_span) - 1 if n_steps is None else n_steps
    return _euler(estimator, x_start, mu, cond, t_span, 0, n, w=w, on_step=on_step, checkpoint_fn=checkpoint_fn)


def rollout_window(
    estimator,
    x_start: torch.Tensor,
    mu: torch.Tensor,
    cond: torch.Tensor,
    start: int,
    length: int,
    *,
    w: float = W,
    t_span: torch.Tensor | None = None,
    checkpoint_fn: Callable | None = None,
) -> list[torch.Tensor]:
    """从 t_span[start] 对应的状态 x_start 起递推 length 步（窗口内不重置学生）。返回长度 length+1。"""
    if t_span is None:
        t_span = make_t_span(device=x_start.device, dtype=x_start.dtype)
    if start + length > len(t_span) - 1:
        raise ValueError(f"窗口 [{start}, {start + length}) 超出 {len(t_span) - 1} 步网格")
    return _euler(estimator, x_start, mu, cond, t_span, start, length, w=w, on_step=None, checkpoint_fn=checkpoint_fn)
