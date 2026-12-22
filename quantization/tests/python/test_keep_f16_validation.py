"""keep-f16 结构校验纯函数单测：count_distill_extra / checked_f16_groups（validate_prefill_q4_0）。

checked_f16_groups 只认可显式声明的实验，按模型结构逐张量核对，不能由候选直方图反推
策略。这里用 SimpleNamespace 伪造 Reader（.fields / .tensors），构造：无声明、合法
声明、重复声明、未知组、缺矩阵、恢复错层、未声明组被恢复，以及"直方图正确但 dit 组
一个矩阵与 fsq 矩阵精度互换"的反例。
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # quantization/

from validate_prefill_q4_0 import checked_f16_groups, count_distill_extra  # E402 由 ruff.toml 豁免

PROJECTIONS = ("self_attn.q", "self_attn.k", "self_attn.v", "self_attn.o", "mlp.gate", "mlp.up", "mlp.down")
DIT_MLP = {f"dit.decoder.layers.{i}.{p}_proj.weight" for i in range(1, 8) for p in PROJECTIONS[4:]}
FSQ = {"fsq_layer.in_proj.weight", "fsq_layer.out_proj.weight"}
ENC_PROJ = {"enc_to_lm_proj.weight"}
BASE = {f"base-{i}": {f"base_lm.layers.{i}.{p}_proj.weight" for p in PROJECTIONS} for i in range(24)}
# 受检矩阵全集：声明外的组必须保持 Q8_0
ALL_MATRICES = DIT_MLP | FSQ | ENC_PROJ | set().union(*BASE.values())
# dit 全 F16 实验的补充检查范围：dit.* 下任何非 F16 都拒绝
DIT_OTHERS = {"dit.in_proj.weight", "dit.out_proj.weight", "dit.cfg_mlp.linear_1.weight",
              "dit.decoder.layers.0.mlp.gate_proj.weight", "dit.decoder.layers.3.self_attn.q_proj.weight"}


def fake_reader(keep_f16: str | None, types: dict[str, str]) -> SimpleNamespace:
    """伪造 GGUFReader：keep_f16 为 None 表示文件无 quantize.keep_f16 字段。"""
    fields = {}
    if keep_f16 is not None:
        fields["quantize.keep_f16"] = SimpleNamespace(contents=lambda: keep_f16)
    tensors = [SimpleNamespace(name=n, tensor_type=SimpleNamespace(name=t)) for n, t in types.items()]
    return SimpleNamespace(fields=fields, tensors=tensors)


def model_types(f16_names: set[str]) -> dict[str, str]:
    """默认口径：受检矩阵 Q8_0、其余 dit.* F16；f16_names 指定的矩阵改为 F16。"""
    types = dict.fromkeys(ALL_MATRICES, "Q8_0")
    types.update(dict.fromkeys(DIT_OTHERS, "F16"))
    types.update(dict.fromkeys(f16_names, "F16"))
    return types


def histogram(types: dict[str, str]) -> dict[str, int]:
    return {t: sum(v == t for v in types.values()) for t in ("Q8_0", "F16")}


class TestCountDistillExtra(unittest.TestCase):
    def test_official_and_distill_pass(self):
        self.assertEqual(count_distill_extra(["a", "b"]), 0)
        names = [f"dit.cfg_mlp.linear_{i}.{'weight' if j == 0 else 'bias'}" for i in (1, 2) for j in (0, 1)]
        self.assertEqual(count_distill_extra(names), 4)
        self.assertEqual(count_distill_extra(iter(names)), 4, "接受生成器")
        self.assertEqual(count_distill_extra(dict.fromkeys(names)), 4, "接受字典（迭代键）")

    def test_partial_set_rejected(self):
        for n in (1, 2, 3, 5):
            with self.subTest(n=n), self.assertRaises(AssertionError):
                count_distill_extra([f"dit.cfg_mlp.{i}.weight" for i in range(n)])


class TestCheckedF16Groups(unittest.TestCase):
    def test_no_field(self):
        self.assertEqual(checked_f16_groups(fake_reader(None, model_types(set()))), set())

    def test_valid_declarations(self):
        cases = [
            ("dit", DIT_MLP),
            ("fsq", FSQ),
            ("enc-proj", ENC_PROJ),
            ("base-3", BASE["base-3"]),
            (
                "base-0-v,base-23-down",
                {"base_lm.layers.0.self_attn.v_proj.weight", "base_lm.layers.23.mlp.down_proj.weight"},
            ),
            ("dit,fsq,base-3", DIT_MLP | FSQ | BASE["base-3"]),
        ]
        for decl, f16_names in cases:
            with self.subTest(decl):
                groups = checked_f16_groups(fake_reader(decl, model_types(f16_names)))
                self.assertEqual(groups, set(decl.split(",")))

    def test_duplicate_declaration_rejected(self):
        with self.assertRaisesRegex(ValueError, "无效的 quantize.keep_f16"):
            checked_f16_groups(fake_reader("dit,dit", model_types(DIT_MLP)))

    def test_unknown_group_rejected(self):
        for decl in ("base-24", "foo", "dit,", "FSQ", "base-3-foo", "base-3,base-3-up"):
            with self.subTest(decl=decl), self.assertRaisesRegex(ValueError, "无效的 quantize.keep_f16"):
                checked_f16_groups(fake_reader(decl, model_types(set())))

    def test_missing_matrix_rejected(self):
        types = model_types(BASE["base-3"])
        del types["base_lm.layers.3.self_attn.q_proj.weight"]
        with self.assertRaisesRegex(ValueError, r"base_lm\.layers\.3\.self_attn\.q_proj\.weight 应为 F16，实得 None"):
            checked_f16_groups(fake_reader("base-3", types))

    def test_wrong_layer_restored_rejected(self):
        # 声明 base-3，第 3 层已恢复，但第 4 层也被恢复 → 第 4 层应保持 Q8_0
        types = model_types(BASE["base-3"] | BASE["base-4"])
        with self.assertRaisesRegex(ValueError, r"base_lm\.layers\.4\..*应为 Q8_0"):
            checked_f16_groups(fake_reader("base-3", types))
        # 声明的层未恢复同样拒绝
        with self.assertRaisesRegex(ValueError, r"base_lm\.layers\.3\..*应为 F16"):
            checked_f16_groups(fake_reader("base-3", model_types(set())))

    def test_undeclared_group_restored_rejected(self):
        types = model_types(FSQ | ENC_PROJ)
        with self.assertRaisesRegex(ValueError, "enc_to_lm_proj.weight 应为 Q8_0"):
            checked_f16_groups(fake_reader("fsq", types))

    def test_histogram_correct_swap_rejected(self):
        # 反例：Q8_0/F16 计数与声明 dit 的预期直方图完全一致，但 dit 层 1 的 gate_proj 为
        # Q8_0、fsq_layer.in_proj.weight 为 F16（两个组各错一个）
        types = model_types(DIT_MLP)
        types["dit.decoder.layers.1.mlp.gate_proj.weight"] = "Q8_0"
        types["fsq_layer.in_proj.weight"] = "F16"
        self.assertEqual(histogram(types), histogram(model_types(DIT_MLP)), "反例前提：直方图与合法产物相同")
        with self.assertRaisesRegex(ValueError, r"dit\.decoder\.layers\.1\.mlp\.gate_proj\.weight 应为 F16"):
            checked_f16_groups(fake_reader("dit", types))

    def test_dit_group_requires_all_dit_f16(self):
        types = model_types(DIT_MLP)
        types["dit.in_proj.weight"] = "Q8_0"
        with self.assertRaisesRegex(ValueError, "DiT 全 F16 实验中仍存在其他精度"):
            checked_f16_groups(fake_reader("dit", types))


if __name__ == "__main__":
    unittest.main()
