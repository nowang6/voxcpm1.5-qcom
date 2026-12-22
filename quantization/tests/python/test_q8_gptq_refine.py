"""全量 GPTQ 的分块顺序、尺度、形状和逐条误差。"""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from gguf import GGMLQuantizationType, GGUFReader, GGUFWriter

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from q8_gptq_refine import ORDERED_LAYERS, compare, encode, ordered_gptq
from q8_rounding_experiment import compensate


class TestOrderedGptq(unittest.TestCase):
    def setUp(self):
        rng = torch.Generator().manual_seed(42)
        self.w = torch.randn(8, 96, generator=rng).half().float()
        blocks = self.w.reshape(-1, 32)
        scale = (blocks.abs().amax(1, keepdim=True) / 127).half()
        codes = (blocks / scale.float()).round().to(torch.int8)
        self.raw = torch.cat([scale.view(torch.uint8), codes.view(torch.uint8)], dim=1)
        x = torch.randn(180, 96, generator=rng)
        x[:, 32:64] *= 4
        x[:, 64:] *= 2
        self.gram = x.T @ x

    def test_permutation_and_inverse(self):
        indices = torch.arange(96).roll(-32)
        raw = self.raw.reshape(8, 3, 34).roll(-1, 1)
        expected, _ = compensate(self.w[:, indices], raw, self.gram[indices][:, indices])
        got = ordered_gptq(self.w, self.raw, self.gram)
        with patch("q8_rounding_experiment.compensate", return_value=(expected.flatten(), None)):
            self.assertTrue(torch.equal(ordered_gptq(self.w, self.raw, self.gram), got))
        self.assertTrue(torch.equal(got, expected.roll(1, 1).reshape_as(got)))
        self.assertTrue(torch.equal(got[:, :2], self.raw[:, :2]))
        self.assertFalse(torch.equal(got, compensate(self.w, self.raw, self.gram)[0]))

    def test_encode_a12_layer_selection(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        baseline, fp16, output = [Path(tmp.name) / name for name in ("mat19", "fp16", "a12")]
        names = [f"base_lm.layers.{i}.self_attn.q_proj.weight" for i in (13, 15, 16)]
        raw = self.raw.reshape(8, -1)
        for path, data, dtype in (
            (baseline, raw, GGMLQuantizationType.Q8_0),
            (fp16, self.w.half(), GGMLQuantizationType.F16),
        ):
            writer = GGUFWriter(str(path), "voxcpm-unified")
            for name in names:
                writer.add_tensor(name, data.numpy(), raw_dtype=dtype)
            writer.write_header_to_file()
            writer.write_kv_data_to_file()
            writer.write_tensors_to_file()
            writer.close()

        original = baseline.read_bytes()
        encode(baseline, fp16, dict.fromkeys(names[:2], self.gram), output, ORDERED_LAYERS)
        actual = {t.name: torch.from_numpy(t.data.copy()) for t in GGUFReader(output).tensors}
        ordered = ordered_gptq(self.w, raw, self.gram)
        plain, _ = compensate(self.w, raw, self.gram)
        self.assertFalse(torch.equal(ordered, plain))
        self.assertFalse(torch.equal(plain, raw))
        self.assertTrue(torch.equal(actual[names[0]], ordered))
        self.assertTrue(torch.equal(actual[names[1]], plain))
        self.assertTrue(torch.equal(actual[names[2]], raw))
        self.assertEqual(baseline.read_bytes(), original)

    def test_ties_and_shape(self):
        gram = torch.eye(96)
        self.assertTrue(torch.equal(ordered_gptq(self.w, self.raw, gram), self.raw))
        with self.assertRaises(ValueError):
            ordered_gptq(self.w, self.raw, gram[:32])

    def test_per_recording(self):
        ref = (torch.tensor([[2.0, 0.0], [0.0, 4.0]]), torch.zeros(3, 2))
        cand = (torch.tensor([[2.0, 1.0], [1.0, 4.0]]), torch.tensor([[1, 0], [0, 0], [1, 1]]))
        self.assertEqual(compare(ref, cand, [1, 2]), {"flips": [1, 2], "err": [0.5, 0.25]})
