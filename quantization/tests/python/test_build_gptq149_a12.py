"""用临时文件验证 A12 校准与发布，跳过 CUDA 和真实模型。"""

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import build_gptq149_a12 as a12


class TestBuildA12(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = self.root / "source.gguf"
        self.source.write_bytes(b"fp16")
        self.output = self.root / "deploy.gguf"
        self.run = self.enterContext(patch.object(a12.subprocess, "run"))

    def mock_calibration(self):
        def tensor(name, dtype):
            return SimpleNamespace(name=name, tensor_type=SimpleNamespace(name=dtype))

        self.names = [f"base_lm.layers.{i // 7}.proj{i % 7}.weight" for i in range(149)]
        tensors = [tensor(name, "Q8_0") for name in self.names]
        tensors.extend([tensor("base_lm.layers.23.v.weight", "F16"), tensor("residual_lm.layers.0.v.weight", "Q8_0")])
        self.enterContext(patch.object(a12, "GGUFReader")).return_value.tensors = tensors
        self.enterContext(patch.object(a12.scale, "check_weight"))
        self.enterContext(patch.object(a12.torch.cuda, "is_available", return_value=False))
        (self.root / "train.jsonl").touch()
        self.enterContext(patch.object(a12.scale.qa, "checked_f16_groups"))
        self.samples = self.enterContext(patch.object(a12.scale, "samples", return_value={"train": ["sample"]}))
        self.enterContext(patch.object(a12.scale, "load_model"))
        self.collect = self.enterContext(patch.object(a12.refine.rounding, "collect_gram"))

        def encode(baseline, source, grams, path, layers):
            self.assertTrue(source.samefile(self.source))
            self.assertEqual(layers, {1, 2, 3, 4, 7, 9, 12, 13, 14, 18, 19, 22})
            path.write_bytes(b"candidate")

        self.enterContext(patch.object(a12.refine, "encode", side_effect=encode))
        return tensors

    def test_publish_verified_candidate(self):
        self.mock_calibration()
        with patch.object(a12, "A12_SHA256", hashlib.sha256(b"candidate").hexdigest()):
            a12.build(self.source, self.output, manifest=self.root)
        self.samples.assert_called_once_with(self.root, "cpu", validation_count=0, audiovae=None)
        self.assertEqual(self.collect.call_args.args[1:], (["sample"], self.names))
        self.assertEqual(self.output.read_bytes(), b"candidate")
        self.assertEqual(set(self.root.iterdir()), {self.source, self.output, self.root / "train.jsonl"})

    def test_reject_incomplete_layout_before_calibration(self):
        tensors = self.mock_calibration()
        tensors.pop(0)
        with self.assertRaisesRegex(ValueError, "149"):
            a12.build(self.source, self.output, manifest=self.root)
        self.samples.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_cache_requires_matching_source_and_skips_calibration(self):
        cache = self.root / "cache.gguf"
        cache.write_bytes(b"candidate")
        self.enterContext(patch.object(a12, "A12_SHA256", hashlib.sha256(b"candidate").hexdigest()))
        with self.assertRaisesRegex(ValueError, "实验权重不匹配"):
            a12.build(self.source, self.output, cache=cache)
        self.enterContext(patch.object(a12.scale, "FP16_SHA256", hashlib.sha256(b"fp16").hexdigest()))
        a12.build(self.source, self.output, cache=cache, manifest=self.root)
        self.assertTrue(cache.samefile(self.output))
        self.run.assert_not_called()

    def test_reject_wrong_source(self):
        with self.assertRaisesRegex(ValueError, "实验权重不匹配.*source"):
            a12.build(self.source, self.output)
        self.assertEqual(list(self.root.iterdir()), [self.source])

    def test_reject_wrong_digest_and_clean_up(self):
        self.mock_calibration()
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            a12.build(self.source, self.output, manifest=self.root)
        self.assertEqual(set(self.root.iterdir()), {self.source, self.root / "train.jsonl"})

    def test_existing_output_untouched(self):
        self.output.write_bytes(b"existing")
        with self.assertRaises(FileExistsError):
            a12.build(self.source, self.output)
        self.run.assert_not_called()
        self.assertEqual(self.output.read_bytes(), b"existing")

    def test_train_only_without_validation_manifest(self):
        rows = [{"text": str(i), "audio": str(i), "duration": 4, "uttid": i} for i in range(64)]
        (self.root / "train.jsonl").write_text("\n".join(map(json.dumps, rows)))
        self.enterContext(patch("lm.tokenizer.build_text_tokenizer", return_value=str))
        self.enterContext(patch("tools.extract_prompt_feat.build_vae"))
        self.enterContext(patch("tools.extract_prompt_feat.extract_prompt_feat"))
        self.enterContext(patch.object(a12.scale.qa, "build_prefill_inputs"))
        data = a12.scale.samples(self.root, "cpu", validation_count=0)
        self.assertEqual(set(data), {"train"})
        self.assertCountEqual([uid for uid, _ in data["train"]], range(64))
