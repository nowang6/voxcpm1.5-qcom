"""蒸馏求解器 sample_patch_distill 的契约测试（TESTING_GUIDE §2，S1～S5）。

只用 CPU、小张量；估计器为记录调用的伪对象，不加载权重。
官方版 sample_patch 首步跳过估计器的用例见 test_dit.py。
"""

import numpy as np
import pytest
import torch
from dit.sampler import sample_patch_distill

B, C, T, H = 2, 64, 4, 1024
ESTIMATOR_ARGS = ("x_in", "mu_in", "t_in", "cond_in", "dt_in", "w_in")
ON_STEP_KEYS = set(ESTIMATOR_ARGS) | {"v", "x_next"}


class Estimator:
    """伪蒸馏估计器：v = fn(x, mu, t, cond, dt, w)，逐次记录入参。"""

    in_channels = C

    def __init__(self, fn):
        self.fn = fn
        self.calls = []

    def __call__(self, x, mu, t, cond, dt, w):
        self.calls.append(dict(zip(ESTIMATOR_ARGS, (x, mu, t, cond, dt, w), strict=True)))
        return self.fn(x, mu, t, cond, dt, w)


def _inputs(seed=0):
    gen = torch.Generator().manual_seed(seed)
    return torch.randn(B, H, generator=gen), torch.randn(B, C, T, generator=gen)


def _record(steps, step, io):
    steps[step] = {k: v.clone() for k, v in io.items()}


def _sway_grid():
    """默认 sway=1 的 11 个 FP32 网格点：u + (cos(πu/2) - 1 + u)，u 为 1→0 的等距点。

    用 numpy 独立计算，不调用被测的 make_t_span。
    """
    u = np.linspace(1, 0, 11, dtype=np.float32)
    return u + (np.cos(np.pi / 2 * u) - 1 + u)


# ---------------------------------------------------------------------- S1


@pytest.mark.parametrize(
    "options, steps, expected_w",
    [
        ({}, 10, 2.0),
        ({"w": 3.25}, 10, 3.25),
        ({"n_timesteps": 2, "sway_sampling_coef": 0.0, "w": 1.5}, 2, 1.5),
    ],
)
def test_every_step_calls_estimator_with_zero_dt_and_fixed_w(options, steps, expected_w):
    """默认 10 步调估计器 10 次（含第 1 步，无 CFG-Zero* 零初始化）；dt_in 全零、w_in 全为 w。"""
    seen_shapes = []

    def fn(x, mu, t, cond, dt, w):
        seen_shapes.append((tuple(x.shape), tuple(mu.shape), tuple(cond.shape), tuple(t.shape)))
        assert dt.shape == w.shape == t.shape == (B,), "单分支：批量保持 B，不做 CFG 双分支拼接"
        assert torch.equal(dt, torch.zeros_like(dt))
        assert torch.equal(w, torch.full_like(w, expected_w))
        return x

    mu, cond = _inputs()
    est = Estimator(fn)
    x0 = torch.full((B, C, T), 4.0)
    out = sample_patch_distill(est, mu, cond, T, x0=x0, **options)

    assert len(est.calls) == steps
    assert seen_shapes == [((B, C, T), (B, H), (B, C, T), (B,))] * steps
    assert torch.all(est.calls[0]["t_in"] == 1.0), "第 1 步从 t=1 开始"
    assert out.shape == (B, C, T) and torch.all(x0 == 4), "x0 不被改写"


def test_without_x0_uses_seed_temperature_and_patch_size():
    """未给 x0 时才取 randn * temperature：形状 [B, in_channels, patch_size]，同种子可复现。"""
    est = Estimator(lambda x, mu, t, cond, dt, w: torch.zeros_like(x))
    mu, cond = _inputs()

    def run(seed, patch, temperature=1.0):
        torch.manual_seed(seed)
        return sample_patch_distill(est, mu, cond, patch, temperature=temperature)

    assert run(1, 2).shape == (B, C, 2) and run(1, 3).shape == (B, C, 3)
    noise = run(1, T)
    assert torch.equal(noise, run(1, T))
    assert not torch.equal(noise, run(2, T))
    assert torch.count_nonzero(run(1, T, temperature=0.0)) == 0
    assert torch.equal(run(1, T, temperature=2.0), 2 * noise)


# ---------------------------------------------------------------------- S2


def test_two_step_linear_grid_euler_update():
    """线性两步（sway=0）：网格 [1, 0.5, 0]，速度取 x 时 4 → 2 → 1。

    传给估计器的 dt 恒 0；Euler 积分用的是相邻网格差 0.5，两者含义不同。
    """
    est = Estimator(lambda x, mu, t, cond, dt, w: x)
    steps = {}
    mu, cond = _inputs()
    x0 = torch.full((B, C, T), 4.0)
    out = sample_patch_distill(
        est, mu, cond, T, n_timesteps=2, sway_sampling_coef=0.0, x0=x0,
        on_step=lambda s, io: _record(steps, s, io),
    )

    assert len(est.calls) == 2
    for call, x_val, t_val in zip(est.calls, (4.0, 2.0), (1.0, 0.5), strict=True):
        assert torch.all(call["x_in"] == x_val), "时间顺序：第 i 步输入为上一更新的 x_next"
        assert torch.all(call["t_in"] == t_val)
        assert torch.equal(call["dt_in"], torch.zeros(B)), "估计器收到的 dt 恒 0"
        assert torch.equal(call["mu_in"], mu) and torch.equal(call["cond_in"], cond)
    for io in steps.values():
        assert torch.all(io["x_next"] < io["x_in"]), "更新符号：x = x - dt·v"
        assert torch.equal(io["x_next"], io["x_in"] - 0.5 * io["v"]), "Euler 时间差为 0.5"
    assert torch.all(out == 1)


# ---------------------------------------------------------------------- S3


def test_default_sway_grid_matches_independent_formula():
    """默认 sway=1：10 次调用的 t 与相邻时间差均来自独立公式的 11 点 FP32 网格。"""
    grid = _sway_grid()
    assert grid[0] == 1.0 and grid[-1] == 0.0 and np.all(np.diff(grid) < 0)

    est = Estimator(lambda x, mu, t, cond, dt, w: torch.ones_like(x))  # v=1 → x_next = x - dt
    steps = {}
    sample_patch_distill(
        est, torch.zeros(B, H), torch.zeros(B, C, T), T, x0=torch.zeros(B, C, T),
        on_step=lambda s, io: _record(steps, s, io),
    )
    assert len(est.calls) == 10 and sorted(steps) == list(range(1, 11))

    for i, call in enumerate(est.calls):
        np.testing.assert_allclose(call["t_in"].numpy(), np.full(B, grid[i], np.float32), rtol=0, atol=1e-6)
        # Euler 时间差只用于更新：x_next = x - dt·1 → dt = x_in - x_next
        io = steps[i + 1]
        dt = (io["x_in"] - io["x_next"])[:, 0, 0].numpy()
        np.testing.assert_allclose(dt, grid[i] - grid[i + 1], rtol=0, atol=1e-6)
        assert np.all(dt > 0)


# ---------------------------------------------------------------------- S4


def _mixed_velocity(x, mu, t, cond, dt, w):
    """依赖全部条件，便于确认批内顺序与条件传递。"""
    return x + cond + mu.mean(dim=1).view(-1, 1, 1) + t.view(-1, 1, 1) + w.view(-1, 1, 1)


def test_fixed_x0_ignores_seed_and_temperature_and_keeps_inputs():
    mu, cond = _inputs()
    gen = torch.Generator().manual_seed(7)
    x0 = torch.randn(B, C, T, generator=gen)
    saved = (mu.clone(), cond.clone(), x0.clone())

    torch.manual_seed(1)
    out_a = sample_patch_distill(Estimator(_mixed_velocity), mu, cond, T, x0=x0, temperature=1.0)
    torch.manual_seed(2)
    out_b = sample_patch_distill(Estimator(_mixed_velocity), mu, cond, T, x0=x0, temperature=7.0)
    assert torch.equal(out_a, out_b)
    for before, after in zip(saved, (mu, cond, x0), strict=True):
        assert torch.equal(before, after), "x0、mu、cond 不被改写"

    # 批内顺序与条件传递：逐条单独采样应与批量结果一致
    for i in range(B):
        single = sample_patch_distill(Estimator(_mixed_velocity), mu[i:i + 1], cond[i:i + 1], T, x0=x0[i:i + 1])
        torch.testing.assert_close(out_a[i], single[0], rtol=0, atol=0)
    assert not torch.equal(out_a[0], out_a[1]), "两条样本条件不同，输出应不同"


# ---------------------------------------------------------------------- S5


def test_on_step_trajectory_is_contiguous():
    grid = _sway_grid()
    steps = {}
    mu, cond = _inputs()
    gen = torch.Generator().manual_seed(3)
    x0 = torch.randn(B, C, T, generator=gen)
    x0_copy = x0.clone()
    est = Estimator(lambda x, mu, t, cond, dt, w: x * t.view(-1, 1, 1) + cond)
    out = sample_patch_distill(est, mu, cond, T, x0=x0, on_step=lambda s, io: _record(steps, s, io))

    assert sorted(steps) == list(range(1, 11))
    assert all(set(io) == ON_STEP_KEYS for io in steps.values())
    assert torch.equal(steps[1]["x_in"], x0_copy)
    for step in range(1, 10):
        assert torch.equal(steps[step]["x_next"], steps[step + 1]["x_in"]), "每步 x_next 即下一步 x_in"
    assert torch.equal(steps[10]["x_next"], out), "末步 x_next 与返回值一致"
    for step, call in zip(range(1, 11), est.calls, strict=True):
        assert all(torch.equal(call[k], steps[step][k]) for k in ESTIMATOR_ARGS), "回调与估计器看到同一输入"
    # 记录的是 clone，返回后不被后续步改写；每步更新按独立网格的时间差计算
    for step in range(1, 11):
        dt = float(grid[step - 1] - grid[step])
        expected_next = steps[step]["x_in"] - dt * steps[step]["v"]
        torch.testing.assert_close(steps[step]["x_next"], expected_next, rtol=0, atol=1e-6)
    assert torch.equal(x0, x0_copy)
