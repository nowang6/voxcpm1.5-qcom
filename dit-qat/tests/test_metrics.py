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
