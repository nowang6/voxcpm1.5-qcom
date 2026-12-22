"""开发集每个有效样本只贡献一次，最差索引仍指向原开发集。"""

import pytest
import torch
from dit_qat.data import Batch
from dit_qat.metrics import DevEvaluator, selection_key


def batch(signs, index):
    mu = torch.tensor(signs, dtype=torch.float32).view(-1, 1)
    x = torch.zeros(len(signs), 64, 4)
    mask = mu.abs().unsqueeze(-1).expand(-1, 1, 4)
    return Batch(mu, x, x, mask, index)


def teacher(x, *args):
    return torch.ones_like(x)


def student(x, mu, *args):
    return torch.ones_like(x) * mu.unsqueeze(-1)


def test_empty_masks_excluded_from_selection_and_step_metrics(monkeypatch):
    batches = [batch([0, 1, 1], 0), batch([0, 0, 0], 1), batch([0, -1], 2)]
    evaluator = DevEvaluator(teacher, batches, z_seed=42)
    monkeypatch.setattr(evaluator, "z_for", lambda i, n, device: torch.zeros(n, 64, 4))
    result = evaluator.evaluate(student)
    assert result["n_valid"] == 3
    assert result["terminal"]["worst_idx"] == 7
    assert selection_key(result) == pytest.approx((0.96, 2 / 3))
    for step in result["per_step"]:
        assert step["cos_mean"] == pytest.approx(1 / 3, abs=1e-6)
        assert step["rel_l2_mean"] == pytest.approx(2 / 3)
    assert result["vel_on_traj"]["cos"] == pytest.approx([1 / 3] * 10)
    assert result["vel_on_traj"]["err"] == pytest.approx([4 / 3] * 10)
    assert evaluator.evaluate(teacher)["terminal"]["cos_p1"] == pytest.approx(1)


def test_all_masks_empty_cannot_select():
    evaluator = DevEvaluator(teacher, [batch([0, 0], 0)], z_seed=42)
    with pytest.raises(ValueError, match="有效掩码"):
        evaluator.evaluate(student)


@torch.no_grad()
def test_teacher_velocity_cache_matches_recomputation():
    """教师速度缓存（自身轨迹各求解点、t 网格）须与每次重算逐位一致；evaluate_terminal 与 evaluate 的轨迹部分一致。"""
    import numpy as np
    from dit_qat.apply import apply_layout
    from dit_qat.losses import field_error, t_grid_losses, velocity
    from dit_qat.model import build_tiny_locdit

    torch.manual_seed(0)
    teacher, student = build_tiny_locdit(), build_tiny_locdit()  # 不同随机权重 → 误差非零
    apply_layout(student, "A", ste=False, act_mode="ggml")
    batches = []
    for i in range(2):
        mu, x = torch.randn(4, 64), torch.randn(4, 64, 4)
        mask = torch.ones(4, 1, 4)
        mask[-1, 0, 2:] = 0
        batches.append(Batch(mu, x, x.clone(), mask, i))
    ev = DevEvaluator(teacher, batches, z_seed=42)
    full = ev.evaluate(student)
    weights = [float(b.mask.sum()) for b in batches]
    ref_grid: dict[str, list[float]] = {str(t): [] for t in ev.t_grid}
    for i, b in enumerate(batches):
        z = ev.z_for(i, b.batch_size, b.mu.device)
        for t, v in t_grid_losses(teacher, student, b, z, ev.t_grid).items():
            ref_grid[str(t)].append(v)
    for t in ev.t_grid:
        assert full["lv_on_grid"][str(t)] == float(np.average(ref_grid[str(t)], weights=weights))
    for k in range(len(ev.t_span) - 1):
        errs = []
        for i, b in enumerate(batches):
            t_k = torch.full((b.batch_size,), float(ev.t_span[k]))
            v_d = velocity(teacher, ev.teacher_traj[i][k], b.mu, t_k, b.cond)
            v_s = velocity(student, ev.teacher_traj[i][k], b.mu, t_k, b.cond)
            errs.append(float(field_error(v_s - v_d, b.mask)[0]))
        assert full["vel_on_traj"]["err"][k] == float(np.average(errs, weights=weights))
    assert ev.teacher_vel is not None and len(ev.teacher_vel) == len(ev.teacher_grid) == 2
    term = ev.evaluate_terminal(student)
    assert term["terminal"] == full["terminal"] and term["per_step"] == full["per_step"]


def test_teacher_retry_after_partial_failure(monkeypatch):
    evaluator = DevEvaluator(teacher, [batch([1], i) for i in range(2)], z_seed=42)
    original = evaluator.z_for

    def fail_second(i, n, device):
        if i == 1:
            raise RuntimeError("interrupted")
        return original(i, n, device)

    monkeypatch.setattr(evaluator, "z_for", fail_second)
    with pytest.raises(RuntimeError, match="interrupted"):
        evaluator._ensure_teacher()
    assert evaluator.teacher_traj is evaluator.teacher_vel is evaluator.teacher_grid is None
    monkeypatch.setattr(evaluator, "z_for", original)
    evaluator._ensure_teacher()
    assert len(evaluator.teacher_traj) == len(evaluator.teacher_vel) == len(evaluator.teacher_grid) == 2
