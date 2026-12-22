"""固定尺度的 GPTQ 与坐标下降，检查分块、回退和校准误差。"""
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from q8_rounding_experiment import compensate, destinations


class TestRounding(unittest.TestCase):
    def setUp(self):
        rng = torch.Generator().manual_seed(42)
        self.w = torch.randn(16, 64, generator=rng).half().float()
        self.w[0, :32] = 0
        blocks = self.w.reshape(-1, 32)
        d = (blocks.abs().amax(1, keepdim=True) / 127).half()
        codes = (blocks / d.float().clamp_min(1e-12)).round().to(torch.int8)
        self.raw = torch.cat([d.view(torch.uint8), codes.view(torch.uint8)], dim=1)
        x = torch.randn(48, 64, generator=rng)
        self.gram = x.T @ x

    def decode(self, raw):
        d = raw[:, :2].contiguous().view(torch.float16).float()
        return (raw[:, 2:].view(torch.int8) * d).reshape_as(self.w)

    def test_tile_boundary_scale_and_error(self):
        for a, b in zip(compensate(self.w, self.raw, self.gram, tile=7),
                        compensate(self.w, self.raw, self.gram, tile=64), strict=True):
            self.assertTrue(torch.equal(a, b))
            self.assertTrue(torch.equal(a[:, :2], self.raw[:, :2]))
            self.assertTrue(torch.equal(a[0], self.raw[0]))
            self.assertFalse(torch.equal(a, self.raw))
            self.assertLessEqual((self.decode(a) - self.w).abs().max(), self.w.abs().max() * (1/254 + 2**-11))

    def test_diagonal_no_feedback(self):
        for result in compensate(self.w, self.raw, torch.eye(64)):
            self.assertTrue(torch.equal(result, self.raw))

    def test_cd_loss(self):
        _, cd = compensate(self.w, self.raw, self.gram)
        h = self.gram + torch.eye(64) * self.gram.diagonal().mean() * 0.01

        def loss(raw):
            error = self.decode(raw) - self.w
            return ((error @ h) * error).sum()

        self.assertLess(loss(cd), loss(self.raw))

    def test_scope(self):
        self.assertEqual(destinations("base_lm.layers.1.mlp.gate_proj.weight"), ["gptq", "cd"])
        self.assertEqual(destinations("base_lm.layers.10.self_attn.k_proj.weight"), ["gptq", "cd", "hybrid"])
        self.assertEqual(destinations("base_lm.layers.0.mlp.down_proj.weight"), ["gptq", "cd", "down", "hybrid"])

    def test_bad_input(self):
        for gram in (torch.eye(32), torch.full((64, 64), float("nan"))):
            with self.assertRaises(ValueError):
                compensate(self.w, self.raw, gram)
