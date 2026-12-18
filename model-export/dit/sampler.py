"""ODE 采样胶水（端上调用层参考实现），逐行对齐 VoxCPM-0.5B unified_cfm.py solve_euler。

不属于导出图：时间表弯曲、euler 积分、CFG 双分支、CFG-Zero* 最优缩放都在
调用层完成，估计器 VoxCPMLocDiT 只负责单次前向。
"""

from collections.abc import Callable

import torch

from .dit import VoxCPMLocDiT


def optimized_scale(positive_flat: torch.Tensor, negative_flat: torch.Tensor) -> torch.Tensor:
    """CFG-Zero* 最优缩放因子 st* = <pos, neg> / ||neg||^2。"""
    dot_product = torch.sum(positive_flat * negative_flat, dim=1, keepdim=True)
    squared_norm = torch.sum(negative_flat**2, dim=1, keepdim=True) + 1e-8
    return dot_product / squared_norm


def make_t_span(
    n_timesteps: int,
    sway_sampling_coef: float,
    device: torch.device | str,
    dtype: torch.dtype,
) -> torch.Tensor:
    """1→0 线性等分后 sway 弯曲：t + coef * (cos(π/2·t) - 1 + t)。"""
    t_span = torch.linspace(1, 0, n_timesteps + 1, device=device, dtype=dtype)
    return t_span + sway_sampling_coef * (torch.cos(torch.pi / 2 * t_span) - 1 + t_span)


@torch.no_grad()
def sample_patch(
    estimator: VoxCPMLocDiT,
    mu: torch.Tensor,
    cond: torch.Tensor,
    patch_size: int,
    n_timesteps: int = 10,
    cfg_value: float = 2.0,
    sway_sampling_coef: float = 1.0,
    temperature: float = 1.0,
    use_cfg_zero_star: bool = True,
    x0: torch.Tensor | None = None,
    on_step: Callable[[int, dict], None] | None = None,
) -> torch.Tensor:
    """从高斯噪声去噪生成一个音频 latent patch（对齐 UnifiedCFM.forward + solve_euler）。

    Args:
        estimator: 单步估计器（每次调用以 2B 批量跑 CFG 双分支）。
        mu:   [B, H]     LM 条件向量（无条件分支置零）。
        cond: [B, C, T'] 上一帧音频 latent patch。
        patch_size: 生成 patch 的时间长度 T。
        x0:   可选的初始噪声（默认 randn * temperature）；mock 复现时传入固定值。
        on_step: 可选回调，每次 estimator 调用后触发，参数为
            (step, {"x_in","mu_in","t_in","cond_in","dt_in","v_pred","v","x_next"})，
            其中 v_pred 是 CFG 合并前的 estimator 原始输出 [2B, C, T]。

    Returns:
        预测音频 latent patch，[B, C, patch_size]。
    """
    b, _ = mu.shape
    device, dtype = mu.device, mu.dtype
    x = (
        torch.randn((b, estimator.in_channels, patch_size), device=device, dtype=dtype) * temperature
        if x0 is None
        else x0.clone()
    )

    t_span = make_t_span(n_timesteps, sway_sampling_coef, device, dtype)

    t, dt = t_span[0], t_span[0] - t_span[1]
    zero_init_steps = max(1, int(len(t_span) * 0.04))
    for step in range(1, len(t_span)):
        if use_cfg_zero_star and step <= zero_init_steps:
            # 首步直接输出零速度，不调用估计器
            v = torch.zeros_like(x)
            if on_step is not None:
                on_step(step, {"v": v, "x_next": x - dt * v})
        else:
            # CFG 双分支：有条件 + 无条件（mu 置零）；非 mean_mode 下 dt 恒 0
            x_in = torch.cat([x, x], dim=0)
            mu_in = torch.cat([mu, torch.zeros_like(mu)], dim=0)
            cond_in = torch.cat([cond, cond], dim=0)
            t_in = torch.cat([t.view(1), t.view(1)], dim=0)
            dt_in = torch.zeros(2 * b, device=device, dtype=dtype)

            v_pred = estimator(x_in, mu_in, t_in, cond_in, dt_in)
            dphi_dt, cfg_dphi_dt = torch.split(v_pred, [b, b], dim=0)

            if use_cfg_zero_star:
                st_star = optimized_scale(dphi_dt.view(b, -1), cfg_dphi_dt.view(b, -1))
                st_star = st_star.view(b, *([1] * (v_pred.ndim - 1)))
            else:
                st_star = 1.0
            v = cfg_dphi_dt * st_star + cfg_value * (dphi_dt - cfg_dphi_dt * st_star)

            if on_step is not None:
                on_step(
                    step,
                    {
                        "x_in": x_in, "mu_in": mu_in, "t_in": t_in,
                        "cond_in": cond_in, "dt_in": dt_in,
                        "v_pred": v_pred, "v": v, "x_next": x - dt * v,
                    },
                )

        x = x - dt * v
        t = t - dt
        if step < len(t_span) - 1:
            dt = t - t_span[step + 1]

    return x


@torch.no_grad()
def sample_patch_distill(
    estimator: VoxCPMLocDiT,
    mu: torch.Tensor,
    cond: torch.Tensor,
    patch_size: int,
    n_timesteps: int = 10,
    w: float = 2.0,
    sway_sampling_coef: float = 1.0,
    temperature: float = 1.0,
    x0: torch.Tensor | None = None,
    on_step: Callable[[int, dict], None] | None = None,
) -> torch.Tensor:
    """蒸馏求解：每步单次估计器前向，CFG 已烘焙进 w 嵌入（对齐 UnifiedCFM.distill_solver）。

    与 sample_patch 的差异：无 CFG 双分支拼接、无 CFG-Zero* 最优缩放、
    无前 4% 零初始化步；dt 嵌入输入恒 0（学生训练口径）；w 须等于训练时的
    引导强度（w=2.0）。时间网格与 sample_patch 完全一致。

    Args:
        estimator: 蒸馏学生估计器（含 cfg_mlp，DitConfig(use_distill=True)）。
        mu:   [B, H]     LM 条件向量。
        cond: [B, C, T'] 上一帧音频 latent patch。
        patch_size: 生成 patch 的时间长度 T。
        w:  CFG 引导强度（烘焙标量，须 = 训练 w）。
        x0: 可选的初始噪声（默认 randn * temperature）。
        on_step: 可选回调，每次估计器调用后触发，参数为
            (step, {"x_in","mu_in","t_in","cond_in","dt_in","w_in","v","x_next"})。

    Returns:
        预测音频 latent patch，[B, C, patch_size]。
    """
    b, _ = mu.shape
    device, dtype = mu.device, mu.dtype
    x = (
        torch.randn((b, estimator.in_channels, patch_size), device=device, dtype=dtype) * temperature
        if x0 is None
        else x0.clone()
    )

    t_span = make_t_span(n_timesteps, sway_sampling_coef, device, dtype)
    w_in = torch.full((b,), float(w), device=device, dtype=dtype)

    for step in range(1, len(t_span)):
        t = t_span[step - 1]
        dt = t_span[step - 1] - t_span[step]
        t_in = torch.full((b,), float(t), device=device, dtype=dtype)
        dt_in = torch.zeros(b, device=device, dtype=dtype)  # 学生恒以 dt=0 训练

        v = estimator(x, mu, t_in, cond, dt_in, w_in)

        if on_step is not None:
            on_step(
                step,
                {
                    "x_in": x, "mu_in": mu, "t_in": t_in,
                    "cond_in": cond, "dt_in": dt_in, "w_in": w_in,
                    "v": v, "x_next": x - dt * v,
                },
            )

        x = x - dt * v

    return x
