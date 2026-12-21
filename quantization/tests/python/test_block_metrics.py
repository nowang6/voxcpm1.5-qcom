"""L0 块级门槛纯函数单测（validate_block_level）。

保留组逐字节一致、量化组上界（上界内 / 恰等 / 刚超，用可精确表示的合成阈值隔离浮点
舍入）、折叠布局与元素数不一致、名称集合硬断言、report-only 收尾，以及 check_tensors
在数值超差后继续诊断。阈值常量本身（REL_GATES）不改。
"""
from __future__ import annotations

import contextlib
import io
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch
from gguf import GGMLQuantizationType as QT
from gguf import quantize

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # quantization/

import validate_block_level as l0  # E402 由 ruff.toml 豁免


def q8_row(values: list[float]) -> np.ndarray:
    """按 gguf-py 独立实现量化一行 Q8_0（行宽须为 32 的倍数）。"""
    arr = np.asarray(values, dtype=np.float32)
    return quantize(arr, QT.Q8_0)


class TestPreservedBytesIdentical(unittest.TestCase):
    def test_identical(self):
        a = np.array([1.0, -2.0, 0.5], dtype=np.float16)
        self.assertTrue(l0.preserved_bytes_identical("F16", "F16", a, a.copy()))

    def test_single_byte_flip_fails(self):
        a = np.array([1.0, -2.0, 0.5], dtype=np.float16)
        b = a.copy()
        b.view(np.uint8)[1] ^= 0x01
        self.assertFalse(l0.preserved_bytes_identical("F16", "F16", a, b))

    def test_trailing_singleton_dims_pass(self):
        flat = np.arange(6, dtype=np.float16)
        shaped = flat.reshape(1, 1, 1, 6)
        self.assertTrue(l0.preserved_bytes_identical("F16", "F16", shaped, flat))

    def test_type_or_count_mismatch_fails(self):
        a = np.arange(4, dtype=np.float16)
        self.assertFalse(l0.preserved_bytes_identical("F16", "F32", a, a.astype(np.float32)))
        self.assertFalse(l0.preserved_bytes_identical("F16", "F16", a, a[:3]))


class TestQuantizedGroupCheck(unittest.TestCase):
    def ref_with_amax(self, amax: float = 1.0) -> torch.Tensor:
        r = torch.zeros(2, 32)
        r[0, 0] = amax
        return r

    def test_real_gates_within_and_over(self):
        r = self.ref_with_amax()
        q = r.clone()
        q[0, 1] = 0.001  # rel 1e-3 < Q8_0 上界 ≈4.47e-3
        _, _, rel, ok = l0.quantized_group_check(q, r, "Q8_0")
        self.assertTrue(ok)
        q[0, 1] = 0.01
        _, _, rel, ok = l0.quantized_group_check(q, r, "Q8_0")
        self.assertFalse(ok)
        q[0, 1] = 0.1  # Q4_0 上界 ≈0.1267
        _, _, _, ok = l0.quantized_group_check(q, r, "Q4_0")
        self.assertTrue(ok)
        q[0, 1] = 0.2
        _, _, _, ok = l0.quantized_group_check(q, r, "Q4_0")
        self.assertFalse(ok)

    def test_equality_boundary_with_exact_gate(self):
        # 合成阈值 0.5 可被 float32 精确表示，隔离舍入干扰；闭区间：恰等通过
        r = self.ref_with_amax()
        q = r.clone()
        q[0, 1] = 0.5
        with mock.patch.dict(l0.REL_GATES, {"Q8_0": 0.5}):
            max_d, amax, rel, ok = l0.quantized_group_check(q, r, "Q8_0")
            self.assertEqual((max_d, amax, rel), (0.5, 1.0, 0.5))
            self.assertTrue(ok, "rel == gate 通过")
            q[0, 1] = 0.5000001
            _, _, rel, ok = l0.quantized_group_check(q, r, "Q8_0")
            self.assertFalse(ok, "刚超上界失败")
            q[0, 1] = 0.4999999
            _, _, rel, ok = l0.quantized_group_check(q, r, "Q8_0")
            self.assertTrue(ok)

    def test_amax_from_reference_not_candidate(self):
        r = self.ref_with_amax(1.0)
        q = r.clone()
        q[1, 5] = 50.0  # 候选多出的大值不计入 amax
        _, amax, rel, ok = l0.quantized_group_check(q, r, "Q8_0")
        self.assertEqual(amax, 1.0)
        self.assertFalse(ok)

    def test_zero_and_non_finite(self):
        r = torch.zeros(1, 32)
        _, amax, rel, ok = l0.quantized_group_check(r.clone(), r, "Q8_0")
        self.assertEqual((amax, rel), (0.0, 0.0))
        self.assertTrue(ok, "零幅值且零差异通过")
        q = r.clone()
        q[0, 0] = 1e-30
        _, _, rel, ok = l0.quantized_group_check(q, r, "Q8_0")
        self.assertAlmostEqual(rel, 1.0, places=6, msg="float32(1e-30) 略大于 1e-30")
        self.assertFalse(ok, "零幅值参考下任何差异都判超差")
        q = r.clone()
        q[0, 0] = float("nan")
        _, _, rel, ok = l0.quantized_group_check(q, r, "Q8_0")
        self.assertTrue(np.isnan(rel) and not ok, "NaN 相对误差不抛异常但判失败")

    def test_empty_tensor_current_behavior(self):
        # 当前行为：只有 max_d 对空张量做了保护，amax 的归约仍抛 RuntimeError（真实模型无空张量）
        r = torch.zeros(0, 32)
        with self.assertRaises(RuntimeError):
            l0.quantized_group_check(r.clone(), r, "Q8_0")


class TestAlignFoldedShapes(unittest.TestCase):
    def test_same_shape_untouched(self):
        q, r = torch.zeros(4, 8), torch.zeros(4, 8)
        q2, r2 = l0.align_folded_shapes(q, r, "x")
        self.assertIs(q2, q)
        self.assertIs(r2, r)

    def test_folded_3d_vs_2d_flattened(self):
        r = torch.zeros(3, 32, 64)
        q = torch.zeros(96, 64)
        q2, r2 = l0.align_folded_shapes(q, r, "audio_vae.decoder.model.1.weight")
        self.assertEqual((tuple(q2.shape), tuple(r2.shape)), ((6144,), (6144,)))

    def test_element_count_mismatch_asserts(self):
        with self.assertRaisesRegex(AssertionError, "元素数不一致"):
            l0.align_folded_shapes(torch.zeros(96, 64), torch.zeros(3, 32, 63), "x")


class TestCheckNameSets(unittest.TestCase):
    def test_equal_sets_pass(self):
        l0.check_name_sets({"a": 1, "b": 2}, {"b": 2, "a": 1})

    def test_missing_name_fails_hard(self):
        with self.assertRaisesRegex(AssertionError, "仅基准有 \\['b'\\]"):
            l0.check_name_sets({"a": 1}, {"a": 1, "b": 2})
        with self.assertRaisesRegex(AssertionError, "仅产物有 \\['c'\\]"):
            l0.check_name_sets({"a": 1, "c": 3}, {"a": 1})


class TestFinalizeReport(unittest.TestCase):
    def test_no_failures_prints_pass(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            l0.finalize_report([], report_only=False)
        self.assertIn("全部门槛通过", buf.getvalue())

    def test_failures_report_only_continues(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            l0.finalize_report(["x: bad"], report_only=True)
        self.assertIn("1 项超差", buf.getvalue())
        self.assertIn("report-only", buf.getvalue())

    def test_failures_default_raises(self):
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(AssertionError):
            l0.finalize_report(["x: bad"], report_only=False)


class TestCheck_tensors(unittest.TestCase):
    """数值超差只记录并继续诊断；fp16 基准非 F16 为硬断言。"""

    def test_two_bad_tensors_both_reported(self):
        good = np.linspace(-1, 1, 32, dtype=np.float32)
        ref = {n: (good.astype(np.float16), "F16") for n in ("a.q8", "b.q8", "c.q8", "d.f16")}
        quant = {
            "a.q8": (q8_row(list(good)), "Q8_0"),  # 正常：在上界内
            "b.q8": (q8_row(list(good + 100.0)), "Q8_0"),  # 与参考幅值相差 100 → 超差
            "c.q8": (q8_row(list(good - 100.0)), "Q8_0"),
            "d.f16": (good.astype(np.float16), "F16"),
        }
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            failures, summary, n_preserved = l0.check_tensors(quant, ref)
        self.assertEqual(sorted(f.split(":")[0] for f in failures), ["b.q8", "c.q8"])
        self.assertTrue(all("超上界" in f for f in failures))
        out = buf.getvalue()
        self.assertEqual(out.count("FAIL b.q8") + out.count("FAIL c.q8"), 2, "两个坏张量都打印 FAIL，不中途停止")
        self.assertNotIn("FAIL a.q8", out)
        self.assertEqual(n_preserved, 1)
        self.assertEqual(summary["Q8_0"][0], 3, "三个量化张量都进入汇总")
        self.assertIn(summary["Q8_0"][2], {"b.q8", "c.q8"})
        self.assertGreater(summary["Q8_0"][1], 1.0)

    def test_non_f16_reference_is_hard_assert(self):
        with self.assertRaisesRegex(AssertionError, "非 F16"):
            l0.check_tensors({"a": (np.zeros(2, np.float32), "F16")}, {"a": (np.zeros(2, np.float32), "F32")})


if __name__ == "__main__":
    unittest.main()
