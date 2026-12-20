"""在 cfg-distill 的 uv 环境运行 python -m unittest discover -s tests。"""
import io
import json
import sys
import unittest
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import soundfile as sf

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
        for args in ([], ["--prompt_text", "你好"], ["--prompt_wav", "a.wav"],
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
            sf.write(wav, [0.0], prepare.TARGET_SR, subtype="PCM_16")
        self.prepare(*args)
        self.assertEqual(json.loads(dest.read_text())["ref_audio"], str(wav))
        self.assertEqual(json.loads(self.mode.read_text())["max_per_dataset"], 0)

    def test_single_candidate(self):
        rows = [{"dataset": "d", "speaker": "s", "duration": d, "uttid": k, "audio": k, "ref_audio": ""}
                for k, d in zip("abc", (5, 12, 40), strict=True)]
        self.assertEqual(prepare.assign_ref_audio(rows, 3, 10, 42), 2)
        self.assertEqual([r["ref_audio"] for r in rows], ["", "a", "a"])

    def test_duplicate_subset(self):
        paths = [self.src, self.root / "other/train.jsonl"]
        with self.assertRaisesRegex(SystemExit, "重复"):
            self.prepare("--subset_manifest", *map(str, paths))
        with self.assertRaisesRegex(SystemExit, "重复"):
            prepare.write_subset_manifests(paths, self.out)
        self.assertFalse(self.out.exists())

    def test_legacy_wav_and_partial(self):
        path = self.out / "audio/d/s/a.wav"
        path.parent.mkdir(parents=True)
        sf.write(path, [0.0], 16000)
        with self.assertRaisesRegex(ValueError, "16000"):
            prepare._emit([], Counter(), dataset="d", speaker="s", uttid="a",
                          out_dir=self.out, cfg={}, src=None, text="x")
        (self.mode.parent / "_partial").mkdir(parents=True)
        with self.assertRaisesRegex(SystemExit, "_mode"):
            self.prepare()
        self.assertFalse(self.mode.exists())

    def test_manifest_snapshot_and_resume(self):
        from argparse import Namespace

        from scripts import build_k12_manifest as k12
        from scripts.precompute_dit_conditions import check_resume_inputs

        wavs = self.root / "wavs"
        wavs.mkdir()
        (wavs / "k12_tts_input.json").write_text(json.dumps([{"id": 1, "final": "测试"}]))
        sf.write(wavs / "000001.wav", [0.] * 44100, 44100)
        argv = ["k12", "--wav_dir", str(wavs), "--out_dir", str(self.out), "--chunks_jsonl", ""]
        with patch.object(sys, "argv", argv), redirect_stdout(io.StringIO()):
            k12.main()
            with self.assertRaisesRegex(SystemExit, "重划"):
                k12.main()
        meta = json.loads((self.out / "__meta__.json").read_text())
        root = self.root / "cache"
        root.mkdir()
        args = Namespace(manifest=self.out / "manifests/val.jsonl", out_dir=root, max_samples=0,
                         block=1024, pretrained_path=self.root, dtype="bfloat16")
        inputs = check_resume_inputs(args)
        self.assertEqual(meta["manifests"]["val.jsonl"], {"rows": 1, "sha256": inputs["manifest_sha256"]})
        (root / "__meta__.json").write_text(json.dumps(inputs))
        self.assertEqual(check_resume_inputs(args), inputs)
        args.manifest.write_text("")
        with self.assertRaisesRegex(SystemExit, "manifest_sha256"):
            check_resume_inputs(args)

    def test_lmdb_meta(self):
        from scripts.train_voxcpm_distill import validate_lmdb_meta

        cfg = {
            "patch_size": 4,
            "feat_dim": 64,
            "dit_config": {"hidden_dim": 1024},
            "audio_vae_config": {"sample_rate": 44100},
        }
        (self.root / "config.json").write_text(json.dumps(cfg))
        path = self.root / "__meta__.json"
        with self.assertRaisesRegex(SystemExit, "__meta__"):
            validate_lmdb_meta(self.root, self.root)
        meta = {
            "patch_size": 4,
            "sample_rate": 44100,
            "pretrained_path": str(self.root),
            "dtype": "bfloat16",
            "block": 1,
            "total_patches": 1,
            "shapes": {"mu": [1024], "x1": [64, 4], "cond": [64, 4], "mask": [1, 4]},
        }
        path.write_text(json.dumps(meta))
        self.assertEqual(validate_lmdb_meta(self.root, self.root), meta)
        for key, value in {
            "patch_size": 2,
            "sample_rate": 16000,
            "pretrained_path": "/other",
            "shapes": {**meta["shapes"], "x1": [64, 2]},
        }.items():
            path.write_text(json.dumps({**meta, key: value}))
            with self.assertRaisesRegex(SystemExit, key):
                validate_lmdb_meta(self.root, self.root)

    def test_protect_finished_training(self):
        from scripts import train_voxcpm_distill as train

        final = self.out / "final/model.safetensors"
        final.parent.mkdir(parents=True)
        final.write_bytes(b"original")
        with (
            patch.object(sys, "argv", ["train", "--save_path", str(self.out)]),
            self.assertRaisesRegex(SystemExit, "拒绝覆盖"),
        ):
            train.main()
        self.assertEqual(final.read_bytes(), b"original")
        self.assertFalse((self.out / "train.log").exists())

    def test_empty_prompt(self):
        from voxcpm.model.utils import load_audio

        path = self.root / "empty.wav"
        with sf.SoundFile(path, mode="w", samplerate=44100, channels=1):
            pass
        with self.assertRaisesRegex(ValueError, "音频为空"):
            load_audio(str(path))

    def test_failed_shard_preserves_completed_partial(self):
        with patch.object(sys, "argv", ["prepare", "--raw_dir", str(self.root),
                                        "--out_dir", str(self.out)]), patch.object(prepare, "Pool") as pool, \
                redirect_stdout(io.StringIO()):
            pool.return_value.__enter__.return_value.imap_unordered.return_value = [
                ("d", "bad.tar", [], Counter(), "16000 Hz"),
                ("d", "good.tar", [], Counter(), None),
            ]
            with self.assertRaisesRegex(SystemExit, "1 个分片失败"):
                prepare.main()
        self.assertTrue((self.mode.parent / "_partial/d__good.jsonl").is_file())
        self.assertFalse((self.mode.parent / "train.jsonl").exists())
