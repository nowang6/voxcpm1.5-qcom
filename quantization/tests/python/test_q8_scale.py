"""小矩阵验证尺度候选、加权误差、L0 误差界和原编码回退。"""
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from q8_scale_experiment import search


class TestScaleSearch(unittest.TestCase):
    def setUp(self):
        self.w = torch.randn(3, 64, generator=torch.Generator().manual_seed(42)).half().float()
        self.w[0, :32] = 0
        self.w[0, 32:] = 1e-7
        blocks = self.w.reshape(-1, 32)
        scale = blocks.abs().amax(1, keepdim=True) / 127
        codes = (blocks / scale.clamp_min(1e-30)).round().to(torch.int8)
        self.raw = torch.cat([scale.half().view(torch.uint8), codes.view(torch.uint8)], 1)

    def test_objectives_and_bounds(self):
        energy = torch.arange(64).float().square()
        outputs, scores = search(self.w, self.raw, energy)
        self.assertLess(scores[1, 0], scores[0, 0])
        self.assertLess(scores[2, 1], scores[0, 1])
        for i, raw in enumerate([self.raw, *outputs]):
            scale = raw[:, :2].contiguous().view(torch.float16).float()
            decoded = (scale * raw[:, 2:].view(torch.int8)).reshape_as(self.w)
            err = (decoded - self.w).abs()
            self.assertLessEqual(err.max(), self.w.abs().max() * (1 / 254 + 2**-11))
            self.assertTrue(torch.equal(raw[0], self.raw[0]))
            torch.testing.assert_close(scores[i, 0], err.square().double().sum(), rtol=1e-6, atol=0)
            torch.testing.assert_close(scores[i, 1], (err.square() * energy).double().sum(), rtol=1e-6, atol=0)

    def test_equal_weights_and_zero_weight_fallback(self):
        (mse, weighted), _ = search(self.w, self.raw, torch.ones(64))
        self.assertTrue(torch.equal(mse, weighted))
        (_, weighted), _ = search(self.w, self.raw, torch.zeros(64))
        self.assertTrue(torch.equal(self.raw, weighted))

    def test_bad_energy(self):
        for x in [torch.ones(32), -torch.ones(64), torch.full((64,), float("nan"))]:
            with self.assertRaises(ValueError):
                search(self.w, self.raw, x)
