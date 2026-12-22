"""AWQ 共享通道折叠、Q8_0 舍入和原尺度回退。"""

import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from q8_awq_experiment import ActivationStats, fold, search, simulate_q8


class TestAwq(unittest.TestCase):
    def test_streaming_samples_match_concatenation(self):
        x = torch.randn(37, 32)
        stats = ActivationStats()
        for part in x.split([3, 2, 12, 20]):
            stats.add(part)
        torch.testing.assert_close(stats.total / stats.count, x.abs().mean(0))
        torch.testing.assert_close(torch.cat(stats.samples), x[::8])
        self.assertTrue(all(t.untyped_storage().nbytes() == t.numel() * t.element_size() for t in stats.samples))

    def test_q8_rounding(self):
        w = torch.zeros(2, 32)
        w[0, :5] = torch.tensor([127, 0.5, -0.5, 1.49, -1.5])
        expected = w.clone()
        expected[0, :5] = torch.tensor([127, 1, -1, 1, -2])
        torch.testing.assert_close(simulate_q8(w), expected)

    def test_shared_scale(self):
        rng = torch.Generator().manual_seed(42)
        norm = torch.randn(64, generator=rng).half().float()
        weights = [torch.randn(n, 64, generator=rng).half().float() for n in (16, 8, 8)]
        x = torch.randn(128, 64, generator=rng) * norm
        s, report = search(x, norm, weights, [True, True, False])
        self.assertLess(min(report["losses"]), report["losses"][0])
        n, ws = fold(norm, weights, s)
        for w, scaled in zip(weights, ws, strict=True):
            torch.testing.assert_close(n * scaled, norm * w, rtol=0.001, atol=1e-7)

    def test_identity_on_zero_input(self):
        x = torch.zeros(8, 32)
        s, report = search(x, torch.zeros(32), [torch.ones(4, 32)], [True])
        self.assertEqual(report["alpha"], 0)
        torch.testing.assert_close(s, torch.ones(32))
