"""核对官方与蒸馏模型的默认直方图，以及不同 F16 分组对全文件和 Prefill 子树的影响。"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # quantization/

from validate_prefill_q4_0 import (  # sys.path 注入先于 import：E402 由 ruff.toml 的 per-file-ignores 豁免
    EXPECT_FULL_HISTOGRAM,
    EXPECT_SUBTREE_HISTOGRAM,
    expected_histograms,
)

# 10 层候选的层号（CLI 逐个传入 base-N）
LM10 = {"base-3", "base-7", "base-9", "base-13", "base-16", "base-18", "base-19", "base-20", "base-21", "base-23"}
DISTILL = 4  # dit.cfg_mlp.* 张量数

# (标签, 分组, Q4_0, Q8_0, F16, 子树 Q8_0, 子树 F16)
GROUP_TABLE = [
    ("默认", set(), 16, 313, 254, 287, 93),
    ("dit", {"dit"}, 16, 292, 275, 287, 93),
    ("fsq", {"fsq"}, 16, 311, 256, 285, 95),
    ("enc-proj", {"enc-proj"}, 16, 312, 255, 286, 94),
    ("base-23", {"base-23"}, 16, 306, 261, 280, 100),
    ("dit,fsq", {"dit", "fsq"}, 16, 290, 277, 285, 95),
    ("fsq + 10 层 Base LM", {"fsq"} | LM10, 16, 241, 326, 215, 165),
    ("dit + fsq + 10 层 Base LM", {"dit", "fsq"} | LM10, 16, 220, 347, 215, 165),
]


class TestExpectedHistograms(unittest.TestCase):
    def test_default_official_and_distill(self):
        full, sub = expected_histograms(0)
        self.assertEqual(full, {"Q4_0": 16, "Q8_0": 313, "F16": 250})
        self.assertEqual(sub, {"Q8_0": 287, "F16": 93})
        self.assertEqual(sub, EXPECT_SUBTREE_HISTOGRAM)
        full, sub = expected_histograms(DISTILL)
        self.assertEqual(full, {"Q4_0": 16, "Q8_0": 313, "F16": 254})
        self.assertEqual(sub, {"Q8_0": 287, "F16": 93}, "蒸馏 cfg_mlp 只影响全文件")

    def test_group_table(self):
        for label, groups, q4, q8, f16, sub_q8, sub_f16 in GROUP_TABLE:
            with self.subTest(label):
                full, sub = expected_histograms(DISTILL, groups)
                self.assertEqual(full, {"Q4_0": q4, "Q8_0": q8, "F16": f16})
                self.assertEqual(sub, {"Q8_0": sub_q8, "F16": sub_f16})
                self.assertEqual(sum(full.values()), 579 + DISTILL, "分组只移动类型，总数不变")

    def test_dit_only_moves_full_file(self):
        _, sub_dit = expected_histograms(DISTILL, {"dit"})
        _, sub_default = expected_histograms(DISTILL)
        self.assertEqual(sub_dit, sub_default, "dit 不在 Prefill 子树")

    def test_fsq_moves_subtree(self):
        _, sub_fsq = expected_histograms(DISTILL, {"fsq"})
        _, sub_default = expected_histograms(DISTILL)
        self.assertEqual(sub_default["Q8_0"] - sub_fsq["Q8_0"], 2)
        self.assertEqual(sub_fsq["F16"] - sub_default["F16"], 2)

    def test_base_n_moves_seven_each(self):
        _, sub = expected_histograms(DISTILL, {"base-2", "base-23"})
        _, sub_default = expected_histograms(DISTILL)
        self.assertEqual(sub_default["Q8_0"] - sub["Q8_0"], 14)

    def test_single_projection(self):
        full, sub = expected_histograms(DISTILL, {"base-2", "base-23-up", "base-23-q"})
        self.assertEqual(full, {"Q4_0": 16, "Q8_0": 304, "F16": 263})
        self.assertEqual(sub, {"Q8_0": 278, "F16": 102})

    def test_empty_set_falls_back_to_default(self):
        full, _ = expected_histograms(DISTILL, set())
        self.assertEqual(full, {**EXPECT_FULL_HISTOGRAM, "F16": 250 + DISTILL})


if __name__ == "__main__":
    unittest.main()
