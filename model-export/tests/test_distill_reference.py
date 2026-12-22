"""检查入库的蒸馏 DiT 开环夹具，无需外部权重。"""

from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from dit.sampler import make_t_span
from gguf import GGMLQuantizationType as QT
from tools import common
from tools.record_distill_dit import (
    LAYOUT_COUNTS,
    LAYOUTS,
    REFERENCE,
    TOP_LEVEL,
    detect_layout,
    expected_type,
    load_inputs,
    verify,
)


def test_distill_reference():
    manifest = common.read_manifest()
    captures = common.MOCK_DIR / "captures"
    for kind, count in (("frame", manifest["num_frames"]), ("window", manifest["num_windows"])):
        assert {p.name for p in captures.glob(f"{kind}_*.npz")} == {f"{kind}_{i:04d}.npz" for i in range(count)}
    inputs = load_inputs()
    with np.load(REFERENCE) as data:
        for key, expected in inputs.items():
            np.testing.assert_array_equal(data[key], expected, strict=True)
        ref = data["latent_ref"]
        assert ref.shape == (len(inputs["mu"]), 64, 4) and ref.dtype == np.float32  # [N,64,patch_size]
        assert np.isfinite(ref).all() and np.all(np.linalg.norm(ref, axis=(1, 2)) > 0)
        assert data["cfg_value"].item() == 2.0
        assert data["sway_sampling_coef"].item() == 1.0
        assert data["distill_use_dt"].item() == 0
        grid = make_t_span(10, 1.0, "cpu", torch.float32).numpy()
        np.testing.assert_array_equal(data["t_span"], grid)
        assert data["checkpoint_sha256"].item() == common.DISTILL_DIT_SHA256


def test_reject_wrong_reference():
    with np.load(REFERENCE) as saved:
        data = dict(saved)
    data["latent_ref"][0, 0, 0] += 0.01
    with pytest.raises(AssertionError):
        verify(REFERENCE, data)


def test_checkpoint_digest(tmp_path, monkeypatch):
    from tools.export_weights import collect_dit_distill

    checkpoint = tmp_path / "model.safetensors"
    monkeypatch.setattr(common, "DISTILL_DIT_SAFETENSORS", checkpoint)
    checkpoint.write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA256"):
        collect_dit_distill(checkpoint)


def _fake_dit(layout: str, **overrides) -> dict:
    """按布局构造 91 个伪 dit.* 张量（只含 shape 与 tensor_type，供 detect_layout 使用）。"""
    names = [f"{k}.weight" for k in TOP_LEVEL]
    for i in range(8):
        names += [f"decoder.layers.{i}.self_attn.{p}.weight" for p in ("q_proj", "k_proj", "v_proj", "o_proj")]
        names += [f"decoder.layers.{i}.mlp.{p}.weight" for p in ("gate_proj", "up_proj", "down_proj")]
    tensors = {n: SimpleNamespace(shape=[64, 1024], tensor_type=QT[expected_type(n.removesuffix(".weight"), layout)])
               for n in names}
    tensors.update({n: SimpleNamespace(shape=[1024], tensor_type=QT.F16) for n in ("norm.weight", "in_proj.bias")})
    for n, t in overrides.items():
        tensors[n] = SimpleNamespace(shape=tensors[n].shape, tensor_type=QT[t]) if isinstance(t, str) else t
    return tensors


def test_layout_table_counts():
    """六种布局的逐张量规则须与直方图计数一致，顶层矩阵恒 F16。"""
    assert set(LAYOUT_COUNTS) == set(LAYOUTS) == {"F", "P", "M", "A", "B", "C"}
    for layout in LAYOUTS:
        tensors = _fake_dit(layout)
        hist = Counter(expected_type(n, layout) for n, t in tensors.items() if len(t.shape) == 2)
        assert tuple(hist.get(k, 0) for k in ("F16", "Q8_0", "Q4_0")) == LAYOUT_COUNTS[layout], layout
    assert expected_type("decoder.layers.0.mlp.gate_proj.weight", "P") == "F16"
    assert expected_type("decoder.layers.1.mlp.down_proj.weight", "P") == "Q8_0"
    assert expected_type("decoder.layers.7.self_attn.q_proj.weight", "P") == "F16"
    assert expected_type("decoder.layers.7.self_attn.q_proj.weight", "C") == "Q8_0"
    assert expected_type("decoder.layers.0.mlp.up_proj.weight", "B") == "Q8_0"
    assert expected_type("decoder.layers.7.mlp.up_proj.weight", "B") == "Q4_0"
    assert expected_type("decoder.layers.0.mlp.up_proj.weight", "C") == "Q4_0"
    for top in TOP_LEVEL:
        assert all(expected_type(top, layout) == "F16" for layout in LAYOUTS)
    with pytest.raises(ValueError, match="非二维目标张量名"):
        expected_type("norm.weight", "P")


def test_detect_layout_accepts_all_layouts():
    for layout in LAYOUTS:
        assert detect_layout(_fake_dit(layout)) == layout


def test_detect_layout_rejects_wrong_types():
    # 一维非 F16
    bad = _fake_dit("P")
    bad["in_proj.bias"] = SimpleNamespace(shape=[1024], tensor_type=QT.Q8_0)
    with pytest.raises(ValueError, match="一维张量非 F16"):
        detect_layout(bad)
    # 直方图不匹配任何布局
    with pytest.raises(ValueError, match="不匹配任何布局"):
        detect_layout(_fake_dit("P", **{"decoder.layers.7.mlp.down_proj.weight": "Q4_0"}))
    # 直方图与 P 相同但 Q8 放错位置（顶层矩阵被量化、第 7 层 MLP 回到 F16）
    with pytest.raises(ValueError, match="布局下类型不符"):
        detect_layout(_fake_dit("P", **{
            "in_proj.weight": "Q8_0", "decoder.layers.7.mlp.down_proj.weight": "F16"}))
    # 维度异常
    bad = _fake_dit("P")
    bad["norm.weight"] = SimpleNamespace(shape=[1, 1, 1024], tensor_type=QT.F16)
    with pytest.raises(ValueError, match="维度异常"):
        detect_layout(bad)


@pytest.mark.parametrize("name,layout", [("CFG_Q4", "P"), ("CFG_FP16", "F")])
def test_detect_layout_on_inservice_gguf(name, layout):
    """在役 GGUF 若存在，其 DiT 布局须分别识别为 P / F。"""
    from gguf import GGUFReader

    path = common.ROOT / "models" / common.MODEL_NAMES[name]
    if not path.exists():
        pytest.skip(f"{path.name} 不存在")
    tensors = {t.name[4:]: t for t in GGUFReader(str(path)).tensors if t.name.startswith("dit.")}
    assert len(tensors) == 91
    assert detect_layout(tensors) == layout


def test_record_preserves_custom_symlink(tmp_path, monkeypatch):
    from tools import record_distill_dit as record

    target = tmp_path / "refs" / "current"
    target.parent.mkdir()
    target.write_bytes(b"old")
    link = tmp_path / "out.npz"
    link.symlink_to("refs/current")
    monkeypatch.setattr("sys.argv", ["record", "--out", str(link)])
    monkeypatch.setattr(record, "generate", lambda *a, **kw: {"checkpoint_sha256": "test"})
    monkeypatch.setattr(record, "verify", lambda path, data: None)
    monkeypatch.setattr(torch, "set_num_threads", lambda count: None)
    record.main()
    assert link.is_symlink()
    with np.load(target) as data:
        assert data["checkpoint_sha256"] == "test"
