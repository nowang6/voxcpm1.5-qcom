"""E(e) 与 cfg-distill 归约一致；空掩码跳过并计数；轨迹损失等于逐步 E 的均值。"""

import torch
import torch.nn.functional as F
from dit_qat import losses as L
from dit_qat import solver
from dit_qat.data import Batch
from dit_qat.model import build_tiny_locdit


def _cfg_distill_reference(e: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """内联复刻 unified_cfm.py:379-385（p=0 时 adaptive_loss_weighting 返回 mask）。"""
    losses = F.mse_loss(torch.zeros_like(e), e, reduction="none").mean(dim=1)  # (B,T) = mean_C(e²)
    weights = mask.squeeze(1) * torch.ones_like(losses)
    return (weights * losses).sum() / torch.clamp(torch.sum(mask), min=1.0)


def test_field_error_matches_cfg_distill_reduction():
    torch.manual_seed(0)
    for _ in range(5):
        e = torch.randn(8, 64, 4) * torch.rand(8, 1, 1) * 3
        mask = (torch.rand(8, 1, 4) > 0.3).float()
        ours, skipped = L.field_error(e, mask)
        assert skipped == 0
        torch.testing.assert_close(ours, _cfg_distill_reference(e, mask), rtol=1e-6, atol=1e-7)
        per, valid = L.field_error_per_sample(e, mask)
        assert valid.all() and torch.isfinite(per).all()
        # 每个样本：Σ_t mask·mean_C(e²) / Σ_t mask
        ref_per = ((e.pow(2).mean(1, keepdim=True) * mask).sum((1, 2)) / mask.sum((1, 2)))
        torch.testing.assert_close(per, ref_per, rtol=1e-6, atol=1e-7)


def test_empty_mask_skipped_and_counted():
    e = torch.randn(4, 64, 4, requires_grad=True)
    mask = torch.ones(4, 1, 4)
    mask[1] = 0
    mask[3] = 0
    loss, skipped = L.field_error(e, mask)
    assert skipped == 2
    torch.testing.assert_close(loss, L.field_error(e[[0, 2]], mask[[0, 2]])[0])
    per, valid = L.field_error_per_sample(e, mask)
    assert torch.isnan(per[1]) and torch.isnan(per[3]) and valid.tolist() == [True, False, True, False]
    loss.backward()
    assert e.grad is not None and torch.equal(e.grad[1], torch.zeros_like(e.grad[1]))
    zero, skipped_all = L.field_error(e, torch.zeros_like(mask))
    assert skipped_all == 4 and zero.item() == 0.0
    zero.backward()  # 全空时仍可反传


def test_sample_tz_deterministic_across_devices_and_interpolate():
    b = Batch(torch.randn(6, 64), torch.randn(6, 64, 4), torch.randn(6, 64, 4), torch.ones(6, 1, 4), 0)
    t1, z1 = L.sample_tz(6, torch.Generator().manual_seed(7), "cpu")
    t2, z2 = L.sample_tz(6, torch.Generator().manual_seed(7), "cpu")
    assert torch.equal(t1, t2) and torch.equal(z1, z2) and t1.shape == (6,) and z1.shape == (6, 64, 4)
    assert ((t1 >= 0) & (t1 < 1)).all()
    x = L.interpolate(b.x1, t1, z1)
    torch.testing.assert_close(x[0], (1 - t1[0]) * b.x1[0] + t1[0] * z1[0], rtol=0, atol=0)


def test_single_step_and_trajectory_losses():
    torch.manual_seed(1)
    teacher, student = build_tiny_locdit(), build_tiny_locdit()
    with torch.no_grad():
        for p in student.parameters():
            p.copy_(torch.randn_like(p) * 0.1 + p)
    b = Batch(torch.randn(5, 64), torch.randn(5, 64, 4), torch.randn(5, 64, 4), torch.ones(5, 1, 4), 0)
    t, z = L.sample_tz(5, torch.Generator().manual_seed(3), "cpu")
    lv, v_s, v_d, n = L.single_step_loss(teacher, student, b, t, z)
    assert n == 0 and not v_d.requires_grad and v_s.requires_grad
    x_t = L.interpolate(b.x1, t, z)
    torch.testing.assert_close(lv, L.field_error(v_s - v_d, b.mask)[0])
    torch.testing.assert_close(v_d, teacher(x_t, b.mu, t, b.cond, torch.zeros_like(t), torch.full_like(t, 2.0)))
    # 轨迹：学生 == 教师时损失为 0
    with torch.no_grad():
        traj_d = solver.rollout(teacher, b.mu, b.cond, z)
    ltraj, per_step, n = L.trajectory_loss(traj_d, teacher, b, 0, 4)
    assert n == 0 and per_step.shape == (4,) and ltraj.item() < 1e-12
    # 学生 ≠ 教师：每步误差为逐步 E，均值为 Ltraj；窗口起点为教师轨迹
    ltraj2, per_step2, _ = L.trajectory_loss(traj_d, student, b, 2, 3)
    traj_s = solver.rollout_window(student, traj_d[2], b.mu, b.cond, 2, 3)
    for k in range(3):
        torch.testing.assert_close(per_step2[k], L.field_error(traj_s[k + 1] - traj_d[2 + k + 1], b.mask)[0])
    torch.testing.assert_close(ltraj2, per_step2.mean())
    grid = L.t_grid_losses(teacher, student, b, z, (0.1, 0.9))
    assert set(grid) == {0.1, 0.9} and all(v > 0 for v in grid.values())
    buckets = L.masked_t_bucket_losses(teacher, student, b, t, z)
    assert sum("0." in k for k in buckets) >= 1
