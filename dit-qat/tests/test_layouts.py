"""布局规则表：六种布局的计数、顶层恒 F16、第 0 层与第 1～7 层的 MLP / attn 规则。"""

import pytest
from dit_qat import layouts as L
from dit_qat.fakequant import TARGETS
from dit_qat.model import build_tiny_locdit


@pytest.mark.parametrize("layout", L.LAYOUTS)
def test_counts_match_readme_table(layout):
    targets = L.build_targets(8, layout)
    L.validate_targets(targets, 8)
    assert len(targets) == 65
    c = L.counts(targets)
    assert (c["f16"], c["q8_0"], c["q4_0"]) == L.EXPECTED_COUNTS[layout] == L.expected_counts(layout)
    assert len(L.trainable_names(targets)) == c["q8_0"] + c["q4_0"]


def test_target_names_order_and_content():
    names = L.target_names(8)
    assert len(names) == 65 and len(set(names)) == 65
    assert names[:9] == [f"{k}.weight" for k in L.TOP_LEVEL]
    assert names[9] == "decoder.layers.0.self_attn.q_proj.weight"
    assert names[15] == "decoder.layers.0.mlp.down_proj.weight"
    assert names[-1] == "decoder.layers.7.mlp.down_proj.weight"


@pytest.mark.parametrize("layout", L.LAYOUTS)
def test_top_level_always_f16(layout):
    t = L.build_targets(8, layout)
    assert all(t[f"{k}.weight"] == "f16" for k in L.TOP_LEVEL)
    assert all("cfg_mlp" in k for k in t if k.startswith("cfg_mlp"))


@pytest.mark.parametrize(
    "layout, l0, ln, attn",
    [("F", "f16", "f16", "f16"), ("P", "f16", "q8_0", "f16"), ("M", "q8_0", "q8_0", "f16"),
     ("A", "q8_0", "q8_0", "q8_0"), ("B", "q8_0", "q4_0", "q8_0"), ("C", "q4_0", "q4_0", "q8_0")],
)
def test_layer_rules(layout, l0, ln, attn):
    t = L.build_targets(8, layout)
    for p in L.MLP:
        assert t[f"decoder.layers.0.mlp.{p}.weight"] == l0
        assert all(t[f"decoder.layers.{i}.mlp.{p}.weight"] == ln for i in range(1, 8))
    for p in L.ATTN:
        assert all(t[f"decoder.layers.{i}.self_attn.{p}.weight"] == attn for i in range(8))


def test_tiny_two_layer_rules():
    t = L.build_targets(2, "B")
    assert len(t) == 23
    assert t["decoder.layers.0.mlp.gate_proj.weight"] == "q8_0"
    assert t["decoder.layers.1.mlp.gate_proj.weight"] == "q4_0"
    assert t["decoder.layers.1.self_attn.k_proj.weight"] == "q8_0"
    L.check_against_model(build_tiny_locdit(), t)


def test_invalid_inputs():
    with pytest.raises(ValueError):
        L.build_targets(8, "Q")
    with pytest.raises(ValueError):
        L.target_for("decoder.layers.0.input_layernorm", "F")
    with pytest.raises(ValueError):
        L.target_for("in_proj.bias", "F")
    t = L.build_targets(8, "P")
    bad = dict(t)
    bad["in_proj.weight"] = "q8_0"
    with pytest.raises(ValueError):
        L.validate_targets(bad, 8)
    with pytest.raises(ValueError):
        L.validate_targets({k: v for k, v in t.items() if k != "out_proj.weight"}, 8)
    bad = dict(t)
    bad["in_proj.weight"] = "q5_k"
    with pytest.raises(ValueError):
        L.validate_targets(bad, 8)
    assert set(TARGETS) == {"f16", "q8_0", "q4_0"}


def test_describe():
    assert L.describe(L.build_targets(8, "B")) == "F16=9 Q8_0=35 Q4_0=21"
