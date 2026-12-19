"""在 cfg-distill 的 uv 环境运行 python -m unittest discover -s tests。"""
import io
import json
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from scripts import prepare_tts_data as prepare
from scripts import test_distill_inference as inference
from scripts.precompute_dit_conditions import resume_prefix


class ScriptTests(unittest.TestCase):
    def test_resume_at_rounded_boundary(self):
        rows = [{"duration": 0.1}, {"duration": round(7057 / 44100, 3)}]
        self.assertEqual(resume_prefix(rows, 2, 25, 4), (1, 1))
        self.assertEqual(resume_prefix(rows, 3, 25, 4), (2, 3))
        self.assertEqual(resume_prefix([{}], 10, 25, 4), (0, 0))

    def test_prompt_pair(self):
        for args in (["--prompt_text", "你好"], ["--prompt_wav", "a.wav"],
                     ["--prompt_wav", "a.wav", "--prompt_text", " "]):
            with self.subTest(args=args), patch.object(sys, "argv", ["test", *args]), redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as error:
                    inference.main()
                self.assertEqual(error.exception.code, 2)

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "out"
        self.mode = self.out / "manifests/_mode.json"
        self.src = self.root / "train.jsonl"
        self.src.write_text(json.dumps({"dataset": "aishell3", "speaker": "s", "uttid": "a",
                                        "ref_audio": "/audio/vctk/s/b.wav"}) + "\n")

    def prepare(self, *options):
        argv = ["prepare", "--raw_dir", str(self.root), "--out_dir", str(self.out), *options]
        with patch.object(sys, "argv", argv), patch.object(prepare, "Pool"), redirect_stdout(io.StringIO()):
            prepare.main()

    def test_limit_guard(self):
        self.prepare("--max_per_dataset", "50")
        self.prepare("--max_per_dataset", "50")
        for limit in ("0", "20"):
            with self.assertRaisesRegex(SystemExit, "拒绝混用"):
                self.prepare("--max_per_dataset", limit)
        old = json.loads(self.mode.read_text())
        del old["max_per_dataset"]
        self.mode.write_text(json.dumps(old))
        with self.assertRaisesRegex(SystemExit, "拒绝混用"):
            self.prepare()

    def test_subset_requires_ref_dataset_before_writing(self):
        with self.assertRaisesRegex(SystemExit, "vctk"):
            self.prepare("--datasets", "aishell3", "--subset_manifest", str(self.src))
        self.assertFalse(self.out.exists())

    def test_subset_staging_and_legacy_resume(self):
        args = ["--subset_manifest", str(self.src)]
        with self.assertRaises(FileNotFoundError):
            self.prepare(*args)
        dest = self.mode.parent / "train.jsonl"
        self.assertFalse(dest.exists())
        old = json.loads(self.mode.read_text())
        del old["max_per_dataset"]
        self.mode.write_text(json.dumps(old))
        for path in ("audio/aishell3/s/a.wav", "audio/vctk/s/b.wav"):
            wav = self.out / path
            wav.parent.mkdir(parents=True)
            wav.touch()
        self.prepare(*args)
        self.assertEqual(json.loads(dest.read_text())["ref_audio"], str(wav))
        self.assertEqual(json.loads(self.mode.read_text())["max_per_dataset"], 0)
