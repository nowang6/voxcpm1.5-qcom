"""L1 主验收轨门槛纯函数单测（validate_prefill_q4_0）。

gate_verdict 的三条合取（相对误差 ≤ 门槛、Pearson ≥ 下限、max|Δ| ≤ 10% 参考幅值）各自
单独失败；边界均为闭区间；零参考幅值与非有限指标不抛异常但判失败；KV 口径不传
Pearson。grid_flips（半格 1/18，严格大于才计）与 exact_flips（离散潜变量精确不等）
是两种不同的诊断。阈值常量 REAL_GATES 等不改，只用合成门槛隔离护栏。
"""
from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # quantization/

from validate_prefill_q4_0 import (  # E402 由 ruff.toml 豁免
    FSQ_HALF,
    REAL_CATASTROPHIC_REL,
    REAL_GATES,
    REAL_KV_GATES,
    REAL_SEAM_GATES,
    exact_flips,
    gate_verdict,
    grid_flips,
    rel_error,
)


class TestRelError(unittest.TestCase):
    def test_basic(self):
        self.assertEqual(rel_error(0.5, 2.0), 0.25)
        self.assertEqual(rel_error(0.0, 0.0), 0.0)
        self.assertEqual(rel_error(1e-30, 0.0), 1.0, "零幅值参考：分母取 1e-30")


class TestGateVerdict(unittest.TestCase):
    def test_all_pass(self):
        rel, ok = gate_verdict(0.01, 1.0, 0.02, 0.9999, 0.999)
        self.assertEqual(rel, 0.01)
        self.assertTrue(ok)

    def test_relative_alone_fails(self):
        # d=0.5 ≤ 10%·amp=5、p=1.0 过，只剩相对误差超差
        rel, ok = gate_verdict(0.5, 1.0, 0.4, 1.0, 0.9)
        self.assertFalse(ok)
        self.assertGreater(rel, 0.4)

    def test_pearson_alone_fails(self):
        _, ok = gate_verdict(0.01, 1.0, 0.1, 0.5, 0.99)
        self.assertFalse(ok, "相对误差与护栏都过，只有 Pearson 不足")

    def test_catastrophic_guard_alone_fails(self):
        _, ok = gate_verdict(0.2, 1.0, 0.5, 1.0, 0.99)
        self.assertFalse(ok, "相对门槛 0.5 与 Pearson 都过，只有 10% 护栏拦截")
        _, ok = gate_verdict(REAL_CATASTROPHIC_REL * 1.0, 1.0, 0.5, 1.0, 0.99)
        self.assertTrue(ok, "max|Δ| 恰等于 10% 参考幅值通过")

    def test_closed_boundaries(self):
        # 合成门槛均可精确表示；amp=10 使 d=0.5 同时落在 10% 护栏内
        rel, ok = gate_verdict(0.5, 10.0, 0.5, 0.5, 0.5)
        self.assertEqual(rel, 0.05)
        self.assertTrue(ok, "三条同时取等通过")
        # 真实护栏下：d 恰等于 10%·amp 通过，刚超过失败；护栏按参考幅值缩放
        self.assertTrue(gate_verdict(0.1, 1.0, 0.5, 1.0, 0.99)[1])
        self.assertFalse(gate_verdict(0.1000001, 1.0, 0.5, 1.0, 0.99)[1])
        self.assertTrue(gate_verdict(0.2, 2.0, 0.5, 1.0, 0.99)[1])

    def test_zero_reference_amplitude(self):
        self.assertTrue(gate_verdict(0.0, 0.0, 0.1)[1], "零差异通过")
        self.assertFalse(gate_verdict(1e-30, 0.0, 0.1)[1], "任何差异判超差")
        self.assertFalse(gate_verdict(0.0, 0.0, 0.1, p=0.0, p_gate=0.5)[1])

    def test_non_finite_metrics(self):
        for bad in (float("nan"), float("inf"), -float("inf")):
            with self.subTest(value=bad):
                self.assertFalse(gate_verdict(0.01, 1.0, 0.1, bad, 0.99)[1])
                self.assertFalse(gate_verdict(bad, 1.0, 0.1)[1])
                self.assertFalse(gate_verdict(0.0, bad, 0.1)[1])
        self.assertFalse(gate_verdict(0.0, 1.0, 0.1, p_gate=0.99)[1])

    def test_kv_criterion_ignores_pearson(self):
        self.assertTrue(gate_verdict(0.01, 1.0, REAL_KV_GATES["base_kv"])[1])
        self.assertFalse(gate_verdict(0.02, 1.0, REAL_KV_GATES["base_kv"])[1], "res/base KV 独立判据")

    def test_real_gate_tables_consistent(self):
        self.assertEqual(set(REAL_GATES) | set(REAL_SEAM_GATES), {
            "feat_embed", "combined_embed", "enc_outputs_raw", "enc_outputs", "lm_hidden", "residual_inputs",
            "residual_outputs", "residual_hidden", "seam_raw", "seam_fsq", "seam_stop", "seam_res", "seam_mu",
        })
        self.assertEqual(set(REAL_KV_GATES), {"base_kv", "res_kv"})
        for gate in (*REAL_GATES.values(), *REAL_SEAM_GATES.values()):
            self.assertEqual(len(gate), 2)
            self.assertGreater(gate[0], 0.0)
            self.assertLess(gate[1], 1.0)


class TestFlips(unittest.TestCase):
    def test_grid_flips_half_step_strict(self):
        self.assertEqual(FSQ_HALF, 1.0 / 18.0)
        ref = torch.zeros(3, dtype=torch.float64)
        self.assertEqual(grid_flips(torch.tensor([1.0 / 18.0, 0.0, 0.0], dtype=torch.float64), ref)[0], 0,
                         "恰等于半格不计")
        self.assertEqual(grid_flips(torch.tensor([1.0 / 18.0 + 1e-12, 0.0, 0.0], dtype=torch.float64), ref)[0], 1,
                         "刚大于半格计一次")
        self.assertEqual(grid_flips(torch.zeros(3, dtype=torch.float64), ref), (0, 3))

    def test_exact_flips_on_grid(self):
        grid = torch.tensor([0.0, 1.0 / 9.0, 2.0 / 9.0])
        other = torch.tensor([0.0, 1.0 / 9.0, 1.0 / 9.0])
        self.assertEqual(exact_flips(other, grid), (1, 3))

    def test_two_diagnostics_differ(self):
        # 输出投影后不在格点上的小差值：精确不等计 1，半格阈值计 0
        mine = torch.tensor([0.04, 0.0, 0.0])
        ref = torch.zeros(3)
        self.assertEqual(exact_flips(mine, ref)[0], 1)
        self.assertEqual(grid_flips(mine, ref)[0], 0)
        # 整格翻转两种诊断都计
        self.assertEqual(exact_flips(torch.tensor([1.0 / 9.0]), torch.zeros(1))[0], 1)
        self.assertEqual(grid_flips(torch.tensor([1.0 / 9.0]), torch.zeros(1))[0], 1)
        self.assertTrue(math.isclose(FSQ_HALF, 0.05555555555555555))


if __name__ == "__main__":
    unittest.main()
