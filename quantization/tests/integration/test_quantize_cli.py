"""真实 CLI 对微型 FP16 GGUF 的集成测试：三种产物、dry-run 哨兵、错误路径与非法输入。

每例在临时目录生成小型 FP16 GGUF（make_tiny_gguf.py，真实张量名、缩小维度），运行
build/quantize 后用 GGUFReader 读回，按手写预期清单比较名称集合、形状、类型、透传字节
与反量化误差（独立于 ggml 的 gguf-py 反量化）。不读真实模型，不写 models/ 与 assets/。
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from gguf import GGUFReader

sys.path.insert(0, str(Path(__file__).resolve().parent))  # make_tiny_gguf / cli_common

from cli_common import (  # E402 由 ruff.toml 豁免
    L0_REL_GATES,
    QUANTIZE_BIN,
    dequant_flat,
    numpy_shape,
    run_cli,
    stats_block,
)
from make_tiny_gguf import TINY_EXPECTED_TOTAL, write_tiny_gguf

MODES = {"q4_0": [], "q8_0": ["--type", "q8_0"], "keep": ["--keep-f16", "dit,fsq"]}


class TestQuantizeCli(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not QUANTIZE_BIN.is_file():
            raise unittest.SkipTest(f"缺少 {QUANTIZE_BIN}；先按 quantization/README.md 构建（须 -DGGML_OPENMP=OFF）")
        cls.tmp = tempfile.TemporaryDirectory(prefix="voxcpm-quantize-cli-")
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.tmp_path = Path(cls.tmp.name)
        cls.tiny = cls.tmp_path / "tiny-fp16.gguf"
        cls.spec = {t.name: t for t in write_tiny_gguf(cls.tiny)}
        cls.outputs: dict[str, Path] = {}
        cls.stdouts: dict[str, str] = {}
        for mode, extra in MODES.items():
            out = cls.tmp_path / f"tiny-{mode}.gguf"
            proc = run_cli(["--input", str(cls.tiny), "--output", str(out), "--threads", "3", *extra])
            if proc.returncode != 0:
                raise AssertionError(f"{mode} 量化失败 rc={proc.returncode}\n{proc.stdout}\n{proc.stderr}")
            cls.outputs[mode] = out
            cls.stdouts[mode] = proc.stdout

    def cli(self, *args: str) -> subprocess.CompletedProcess[str]:
        return run_cli(list(args))

    # ---- 1. 三种产物对照手写预期 ----
    def test_products_match_manifest(self):
        from cli_common import reader_tensors

        for mode, out in self.outputs.items():
            with self.subTest(mode):
                tensors = reader_tensors(out)
                self.assertEqual(set(tensors), set(self.spec), "名称集合")
                self.assertEqual(len(tensors), TINY_EXPECTED_TOTAL)
                for name, t in tensors.items():
                    e = self.spec[name]
                    type_name = t.tensor_type.name
                    self.assertEqual(type_name, e.expected[mode], f"{name} 类型")
                    self.assertEqual(numpy_shape(t), e.out_shape(mode), f"{name} 形状（含折叠）")
                    if type_name in ("F16", "F32"):
                        self.assertEqual(t.data.tobytes(), e.array.tobytes(), f"{name} F16 透传字节")
                    elif type_name == "I32":
                        self.assertEqual(t.data.view(np.uint8).tobytes(), e.array.view(np.uint8).tobytes(),
                                         f"{name} I32 透传字节")
                    else:
                        q = dequant_flat(t)
                        ref = e.array.reshape(-1).astype(np.float32)
                        rel = float(np.abs(q - ref).max() / np.abs(ref).max())
                        self.assertLessEqual(rel, L0_REL_GATES[type_name], f"{name} 反量化误差 {rel:.3e}")
        self.assertEqual(sorted(self.outputs), ["keep", "q4_0", "q8_0"])

    def test_histograms_per_mode(self):
        from collections import Counter

        from cli_common import reader_tensors

        expected = {
            "q4_0": {"F16": 79, "Q4_0": 2, "Q8_0": 56, "I32": 1},
            "q8_0": {"F16": 79, "Q8_0": 58, "I32": 1},
            "keep": {"F16": 87, "Q4_0": 2, "Q8_0": 48, "I32": 1},
        }
        for mode, out in self.outputs.items():
            hist = dict(Counter(t.tensor_type.name for t in reader_tensors(out).values()))
            self.assertEqual(hist, expected[mode], mode)
        # 统计行：默认策略 138 张量 = 量化 58（Q4_0 2 + Q8_0 56）+ 保留 80（F16 79 + I32 1），
        # 形状回退 1（转置卷积行宽 170）；quantized 表示输出类型变化
        stats = "\n".join(stats_block(self.stdouts["q4_0"]))
        self.assertIn("tensors: total=138, quantized=58, preserved=80", stats)
        self.assertIn("policy=79, shape=1", stats)
        self.assertIn("keep_f16: dit,fsq", self.stdouts["keep"])

    def test_matrix_keep_changes_only_requested_weights(self):
        from cli_common import reader_tensors

        out = self.tmp_path / "matrix.gguf"
        groups = "base-0-q,base-1-down"
        proc = self.cli("--input", str(self.tiny), "--output", str(out), "--keep-f16", groups)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(GGUFReader(out).fields["quantize.keep_f16"].contents(), groups)
        selected = {"base_lm.layers.0.self_attn.q_proj.weight", "base_lm.layers.1.mlp.down_proj.weight"}
        original = reader_tensors(self.tiny)
        default = reader_tensors(self.outputs["q4_0"])
        actual = reader_tensors(out)
        self.assertEqual(actual.keys(), default.keys())
        self.assertTrue(selected <= actual.keys())
        for name, tensor in actual.items():
            expected = original[name] if name in selected else default[name]
            self.assertEqual(tensor.tensor_type, expected.tensor_type, name)
            self.assertEqual(tensor.data.tobytes(), expected.data.tobytes(), name)

    def test_projection_groups_match_python_qa(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
        from validate_prefill_q4_0 import F16_GROUPS, selected_matrices

        default = {t.name: t.tensor_type for t in GGUFReader(self.outputs["q4_0"]).tensors}
        groups = [g for g in F16_GROUPS if g.startswith("base-0-")]
        self.assertEqual(selected_matrices(groups), F16_GROUPS["base-0"])
        for group in groups:
            with self.subTest(group=group):
                out = self.tmp_path / f"{group}.gguf"
                proc = self.cli("--input", str(self.tiny), "--output", str(out), "--keep-f16", group)
                self.assertEqual(proc.returncode, 0, proc.stderr)
                changed = {t.name for t in GGUFReader(out).tensors if t.tensor_type != default[t.name]}
                self.assertEqual(changed, selected_matrices([group]))

    # ---- 2. dry-run ----
    def test_dry_run_leaves_sentinel_and_matches_real_stats(self):
        sentinel = self.tmp_path / "sentinel.bin"
        payload = os.urandom(1024)
        sentinel.write_bytes(payload)
        proc = self.cli("--input", str(self.tiny), "--output", str(sentinel), "--dry-run", "--threads", "3")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(sentinel.read_bytes(), payload, "dry-run 不得改动已有输出文件")
        self.assertIn("Dry run completed (file_type 2)", proc.stdout)
        self.assertNotIn("output:", proc.stdout)
        stats = stats_block(proc.stdout)
        self.assertTrue(any(line.startswith("size: input=") and "output=" in line for line in stats))
        self.assertEqual(stats, stats_block(self.stdouts["q4_0"]), "dry-run 统计与实际量化一致")

    def test_dry_run_without_output_succeeds(self):
        proc = self.cli("--input", str(self.tiny), "--dry-run")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("Dry run completed", proc.stdout)

    # ---- 3. 错误路径：参数报错为退出码 1 + quantize: 文案；进程异常终止（负 returncode）须区分 ----
    def error_cases(self) -> list[tuple[str, list[str], str]]:
        bad_magic = self.tmp_path / "bad-magic.gguf"
        bad_magic.write_bytes(b"XXXX" + self.tiny.read_bytes()[4:])
        truncated = self.tmp_path / "truncated.gguf"
        truncated.write_bytes(self.tiny.read_bytes()[: len(self.tiny.read_bytes()) // 2])
        needs_q4 = "--keep-f16 requires q4_0"
        return [
            ("已量化输入", ["--input", str(self.outputs["q4_0"])], "only accepts floating-point input tensors"),
            ("损坏魔数", ["--input", str(bad_magic)], "failed to load GGUF input model"),
            ("截断文件", ["--input", str(truncated)], "failed to load GGUF input model"),
            ("输出目录缺失", ["--output", str(self.tmp_path / "no_such_dir" / "x.gguf")],
             "failed to write quantized GGUF file"),
            ("threads=0", ["--threads", "0"], "--threads must be >= 1"),
            ("threads 非数字", ["--threads", "abc"], "invalid integer for --threads"),
            ("keep-f16 重复", ["--keep-f16", "dit", "--keep-f16", "fsq"], "must be specified only once"),
            ("keep-f16 + q8_0", ["--keep-f16", "dit", "--type", "q8_0"], needs_q4),
            ("不支持的类型", ["--type", "unknown"], "--type must be one of: q8_0, q4_0"),
            ("keep-f16 空组", ["--keep-f16", "dit,"], "empty --keep-f16 group"),
            ("keep-f16 base-2 越界", ["--keep-f16", "base-2"], "invalid --keep-f16 group: base-2"),
            ("keep-f16 base-02", ["--keep-f16", "base-02"], "invalid --keep-f16 group: base-02"),
            ("keep-f16 base--1", ["--keep-f16", "base--1"], "invalid --keep-f16 group: base--1"),
            ("keep-f16 未知组", ["--keep-f16", "foo"], "unknown --keep-f16 group: foo"),
            ("keep-f16 base- 空层号", ["--keep-f16", "base-"], "invalid --keep-f16 group: base-"),
            ("未知参数", ["--unknown"], "Unknown argument: --unknown"),
        ]

    def test_error_paths_exit_one_with_message(self):
        for label, extra, message in self.error_cases():
            with self.subTest(label):
                args = list(extra)
                if "--input" not in args:
                    args = ["--input", str(self.tiny), *args]
                if "--output" not in args and "--dry-run" not in args:
                    args = [*args, "--output", str(self.tmp_path / "unused.gguf")]
                proc = self.cli(*args)
                self.assertEqual(proc.returncode, 1, f"{label}: 应为参数/格式报错（退出码 1），"
                                                    f"实际 {proc.returncode}（负数为信号终止）\n{proc.stderr}")
                # ggml/gguf 可能先在 stderr 打印自己的诊断行，工具自身的报错行以 quantize: 开头
                self.assertTrue(any(line.startswith("quantize: ") for line in proc.stderr.splitlines()),
                                f"{label}: 应有 quantize: 报错行\n{proc.stderr}")
                self.assertIn(message, proc.stderr, label)

    def test_missing_output_without_dry_run(self):
        proc = self.cli("--input", str(self.tiny))
        self.assertEqual(proc.returncode, 1)
        self.assertIn("--output is required unless --dry-run is used", proc.stderr)

    def test_missing_input_option(self):
        proc = run_cli(["--output", str(self.tmp_path / "unused.gguf")])
        self.assertEqual(proc.returncode, 1)
        self.assertIn("--input is required", proc.stderr)

    def test_missing_input_file(self):
        proc = self.cli("--input", str(self.tmp_path / "missing.gguf"), "--output", str(self.tmp_path / "x.gguf"))
        self.assertEqual(proc.returncode, 1)
        self.assertIn("--input must point to an existing GGUF file", proc.stderr)

    def test_help_exits_zero(self):
        proc = self.cli("--help")
        self.assertEqual(proc.returncode, 0)
        self.assertIn("--keep-f16", proc.stderr)

    def test_invalid_integer_arguments(self):
        for value in ("4abc", "2.5", "-1", "", "2147483648"):
            with self.subTest(value=value):
                proc = self.cli("--input", str(self.tiny), "--dry-run", "--threads", value)
                self.assertEqual(proc.returncode, 1)
                self.assertIn("--threads", proc.stderr)

    def test_nonfinite_weights_rejected_before_write(self):
        for name in ("base_lm.layers.0.self_attn.q_proj.weight", "audio_vae.decoder.model.1.weight",
                     "dit.decoder.layers.0.mlp.gate_proj.weight"):
            for bad in (np.nan, np.inf, -np.inf):
                with self.subTest(name=name, bad=bad):
                    path = self.tmp_path / "invalid.gguf"
                    path.write_bytes(self.tiny.read_bytes())
                    tensor = next(t for t in GGUFReader(path, mode="r+").tensors if t.name == name)
                    tensor.data.flat[5] = bad
                    tensor.data.flush()
                    del tensor
                    out = self.tmp_path / "nonfinite-output.gguf"
                    proc = self.cli("--input", str(path), "--output", str(out))
                    self.assertEqual(proc.returncode, 1, proc.stderr)
                    self.assertIn(f"non-finite weight in {name} at index 5", proc.stderr)
                    self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()
