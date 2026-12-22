"""权重映射与检查点校验测试（TESTING_GUIDE §3，W1～W7）。

目标：tools/export_weights.py（collect / collect_dit_distill / export）与
tools/common.py（load_distill_state_dict / detect_use_distill）。只用临时文件，
默认路径的 SHA256 失配测试见 test_distill_reference.py。
"""

import hashlib
import sys
from pathlib import Path

import pytest
import torch
from dit import DitConfig, VoxCPMLocDiT
from dit.dit import detect_use_distill as dit_detect_use_distill
from safetensors.torch import save_file
from tools import common, export_weights
from tools.export_weights import collect, collect_dit_distill, export

VAE_SRC, VAE_DST = "decoder.", "audio_vae.decoder."
FLAG_KEY = "dit.cfg_mlp.linear_1.weight"


def _write(path, keys) -> object:
    """按键名写一个全零的 safetensors。"""
    save_file({k: torch.zeros(1) for k in keys}, str(path))
    return path


def _orig_state_dict(keys) -> dict:
    """模拟 load_orig_state_dict 中的 estimator 键（原始前缀 feat_decoder.estimator.）。"""
    return {f"feat_decoder.estimator.{k}": torch.zeros(1) for k in keys}


def test_dit_key_fixture_matches_model_structure(dit_keys):
    """conftest 独立列出的键名清单须与真实模型结构一致（极小配置，仅比键名与维度）。"""
    cfg = DitConfig(
        hidden_size=64, intermediate_size=128, num_attention_heads=4, num_key_value_heads=2,
        rope_short_factor=[1.0] * 8, use_distill=True,
    )
    sd = VoxCPMLocDiT(cfg).state_dict()
    assert set(sd) == set(dit_keys.base) | set(dit_keys.cfg) and len(sd) == 91
    assert all((k in dit_keys.matrices) == (v.ndim == 2) for k, v in sd.items())
    base_only = VoxCPMLocDiT(cfg.model_copy(update={"use_distill": False})).state_dict()
    assert set(base_only) == set(dit_keys.base) and len(base_only) == 87


# ---------------------------------------------------------------------- W1 / W2


def test_collect_rewrites_only_leading_prefix_as_fp32_contiguous():
    w = torch.arange(12, dtype=torch.float16).reshape(3, 4).t()  # 转置后非连续 FP16
    assert not w.is_contiguous()
    full_sd = {
        "decoder.block.weight": w,
        "decoder.inner.decoder.bias": torch.zeros(4, dtype=torch.float16),  # 内层 decoder. 不替换
        "encoder.block.weight": torch.ones(2, 2),  # 同名后缀、不同前缀
        "xdecoder.block.weight": torch.ones(2, 2),
        "unrelated.weight": torch.ones(1),
    }
    sd = collect(full_sd, VAE_SRC, VAE_DST)

    assert set(sd) == {"audio_vae.decoder.block.weight", "audio_vae.decoder.inner.decoder.bias"}
    out = sd["audio_vae.decoder.block.weight"]
    assert out.shape == (4, 3) and out.dtype == torch.float32 and out.is_contiguous()
    assert torch.equal(out, w.float()), "fp16→fp32 无损，值不变"
    assert sd["audio_vae.decoder.inner.decoder.bias"].dtype == torch.float32
    source = full_sd["decoder.block.weight"]  # 输入不被改写
    assert source.dtype == torch.float16 and not source.is_contiguous()


def test_collect_requires_matching_prefix():
    with pytest.raises(AssertionError, match="源 state_dict.*decoder"):
        collect({"encoder.block.weight": torch.ones(2, 2)}, VAE_SRC, VAE_DST)
    with pytest.raises(AssertionError, match="源 state_dict"):
        collect({}, VAE_SRC, VAE_DST)


# ---------------------------------------------------------------------- W3 / W4


def test_collect_dit_distill_accepts_experimental_checkpoint(tmp_path, dit_keys):
    path = tmp_path / "experiment" / "model.safetensors"  # 非默认路径 → 只做结构校验
    path.parent.mkdir()
    gen = torch.Generator().manual_seed(0)
    raw = {k: torch.randn(2, 3, generator=gen).to(torch.bfloat16) for k in dit_keys.base + dit_keys.cfg}
    save_file(raw, str(path))

    sd = collect_dit_distill(path)
    assert len(sd) == 91 and set(sd) == {f"dit.{k}" for k in dit_keys.base + dit_keys.cfg}
    for name, value in sd.items():
        src = raw[name.removeprefix("dit.")]
        assert value.shape == src.shape and value.dtype == torch.float32 and value.is_contiguous()
        assert torch.equal(value, src.float())


@pytest.mark.parametrize(
    "case, message",
    [
        ("missing", "蒸馏权重键数 90"),
        ("extra", "蒸馏权重键数 92"),
        ("cfg_swapped", "cfg_mlp 键应为 4 个"),
    ],
)
def test_collect_dit_distill_rejects_key_count_drift(tmp_path, dit_keys, case, message):
    keys = {
        "missing": dit_keys.base[:86] + dit_keys.cfg,  # 90
        "extra": dit_keys.base + dit_keys.cfg + ("extra.weight",),  # 92
        "cfg_swapped": dit_keys.base + ("extra.weight",) + dit_keys.cfg[:3],  # 91 但 cfg_mlp 只有 3 个
    }[case]
    with pytest.raises(AssertionError, match=message):
        collect_dit_distill(_write(tmp_path / "model.safetensors", keys))


# ---------------------------------------------------------------------- W5 / W6


def test_export_rejects_renamed_distill_key_before_writing(tmp_path, monkeypatch, dit_keys):
    renamed = ("renamed.weight",) + dit_keys.base[1:] + dit_keys.cfg  # 一个普通键改名，总数与 cfg 数不变
    dit_path = _write(tmp_path / "dit.safetensors", renamed)
    pth = tmp_path / "audiovae.pth"
    torch.save({"metadata": {"kwargs": {"sample_rate": 44100}}, "state_dict": {"decoder.test": torch.zeros(1)}}, pth)
    monkeypatch.setattr(export_weights, "AUDIOVAE_PTH", pth)
    monkeypatch.setattr(export_weights, "load_orig_state_dict", lambda: _orig_state_dict(dit_keys.base))
    out = tmp_path / "out" / "unified.safetensors"

    with pytest.raises(AssertionError, match="键集不一致"):
        export(dit_weights=dit_path, output=out)
    assert not out.exists(), "校验失败时不得写出产物"


def test_default_checkpoint_path_requires_matching_digest(tmp_path, monkeypatch):
    checkpoint = tmp_path / "model.safetensors"
    raw = {"in_proj.weight": torch.zeros(2, 1), "cfg_mlp.linear_1.weight": torch.ones(1, 1)}
    save_file(raw, str(checkpoint))
    monkeypatch.setattr(common, "DISTILL_DIT_SAFETENSORS", checkpoint)

    with pytest.raises(ValueError, match="SHA256"):
        common.load_distill_state_dict(checkpoint)  # 已是默认路径但摘要未更新 → 保护分支
    monkeypatch.setattr(common, "DISTILL_DIT_SHA256", hashlib.sha256(checkpoint.read_bytes()).hexdigest())
    loaded = common.load_distill_state_dict(checkpoint)  # 摘要一致 → 放行
    assert set(loaded) == set(raw) and all(torch.equal(loaded[k], v) for k, v in raw.items())

    other = tmp_path / "other.safetensors"
    save_file(raw, str(other))
    assert set(common.load_distill_state_dict(other)) == set(raw), "非默认路径不做摘要校验"


# ---------------------------------------------------------------------- W7


@pytest.mark.parametrize(
    "keys, expected",
    [
        ({"dit.in_proj.weight", "dit.decoder.norm.weight"}, False),
        ({FLAG_KEY}, True),  # 仅探测标志键，不检查其余 3 个 cfg 键
        ({FLAG_KEY, "dit.in_proj.weight"} | {f"dit.cfg_mlp.{p}" for p in (
            "linear_1.bias", "linear_2.weight", "linear_2.bias")}, True),
    ],
)
def test_detect_use_distill_probes_flag_key_only(tmp_path, keys, expected):
    _write(tmp_path / "unified.safetensors", keys)
    assert common.detect_use_distill(tmp_path) is expected
    assert dit_detect_use_distill(tmp_path) is expected  # dit/ 侧共享同一实现


def test_read_weights_selects_modules(tmp_path):
    from weights import read_weights

    path = tmp_path / "unified.safetensors"
    state = {"dit.a": torch.ones(2), "dit_extra.a": torch.zeros(1), "lm.b": torch.arange(3)}
    save_file(state, str(path))
    selected = read_weights(path, ("dit.", "lm."))
    assert set(selected) == {"dit.a", "lm.b"}
    for key, value in selected.items():
        assert torch.equal(value, state[key])
    stripped = read_weights(path, "dit.", strip_prefix=True)
    assert set(stripped) == {"a"} and torch.equal(stripped["a"], state["dit.a"])
    with pytest.raises(ValueError, match="前缀"):
        read_weights(path, "missing.")
    with pytest.raises(ValueError, match="一个模块"):
        read_weights(path, ("dit.", "lm."), strip_prefix=True)


@pytest.mark.parametrize("extra", [True, False], ids=["unexpected", "missing"])
def test_module_load_stays_strict(tmp_path, extra):
    cfg = DitConfig(
        hidden_size=64, intermediate_size=128, num_attention_heads=4, num_key_value_heads=2,
        rope_short_factor=[1.0] * 8,
    )
    model = VoxCPMLocDiT(cfg)
    state = {f"dit.{k}": v for k, v in model.state_dict().items()}
    if extra:
        state["dit.extra"] = torch.zeros(1)
    else:
        del state["dit.in_proj.weight"]
    path = tmp_path / "unified.safetensors"
    save_file(state, str(path))
    with pytest.raises(RuntimeError, match="Unexpected key" if extra else "Missing key"):
        model.load_weights(path)


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        ([], common.DISTILL_DIT_SAFETENSORS),
        (["--dit-weights"], common.DISTILL_DIT_SAFETENSORS),
        (["--dit-weights", "student.safetensors"], Path("student.safetensors")),
        (["--official"], None),
    ],
)
def test_export_cli_mode(monkeypatch, args, expected):
    calls = []
    monkeypatch.setattr(sys, "argv", ["export_weights", *args])
    monkeypatch.setattr(export_weights, "export", lambda **kwargs: calls.append(kwargs))
    export_weights.main()
    assert calls == [{"dit_weights": expected, "output": None}]


def test_export_cli_rejects_conflicting_modes(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["export_weights", "--official", "--dit-weights"])
    with pytest.raises(SystemExit) as exc:
        export_weights.main()
    assert exc.value.code == 2


def test_experiment_cannot_replace_cfg_defaults(tmp_path, monkeypatch):
    from tools import export_gguf, record_distill_dit

    ckpt = tmp_path / "model.safetensors"
    with pytest.raises(ValueError, match="--output"):
        export(dit_weights=ckpt)
    monkeypatch.setattr(sys, "argv", ["record_distill_dit", "--dit-weights", str(ckpt)])
    with pytest.raises(SystemExit, match="2"):
        record_distill_dit.main()
    monkeypatch.setattr(sys, "argv", ["export_gguf", "--weights-dir", str(tmp_path)])
    monkeypatch.setattr(export_gguf, "detect_use_distill", lambda _: True)
    with pytest.raises(SystemExit, match="2"):
        export_gguf.main()


@pytest.mark.parametrize("distill", [False, True])
def test_gguf_reserved_paths(tmp_path, monkeypatch, distill):
    from tools import export_gguf

    save_file({FLAG_KEY if distill else "x": torch.ones(1)}, tmp_path / "unified.safetensors")
    monkeypatch.setattr(export_gguf, "export_unified", lambda *a, **kw: pytest.fail("覆盖默认 GGUF"))
    for output in (None, common.DEFAULT_GGUF_CFG, common.DEFAULT_GGUF_OFFICIAL):
        args = ["export_gguf", "--weights-dir", str(tmp_path)]
        if output:
            link = tmp_path / output.name
            link.symlink_to(output)
            args.extend(["--output", str(link)])
        monkeypatch.setattr(sys, "argv", args)
        with pytest.raises(SystemExit, match="2"):
            export_gguf.main()


def test_archive_names_and_override(tmp_path, monkeypatch):
    from tools import export_gguf

    names = []
    monkeypatch.setattr(export_gguf, "export_unified", lambda path, name, **kw: names.append(name))
    for folder, distill, expected in (
        ("official", False, "Unified"),
        ("cfg/k12_single_v1", True, "Distill-Unified"),
        ("cfg-qat/P-smoke", True, "Distill-QAT-P-smoke"),
    ):
        weights = tmp_path / folder
        weights.mkdir(parents=True)
        save_file({FLAG_KEY if distill else "x": torch.ones(1)}, weights / "unified.safetensors")
        args = ["export_gguf", "--weights-dir", str(weights), "--output", str(tmp_path / "other.gguf")]
        monkeypatch.setattr(sys, "argv", args)
        export_gguf.main()
        assert names[-1] == f"VoxCPM1.5-0.5B-{expected}-fp16"
        monkeypatch.setattr(sys, "argv", [*args, "--model-name", "custom"])
        export_gguf.main()
        assert names[-1] == "custom"


def test_cross_mode_and_reference_guard(tmp_path, monkeypatch):
    from tools import record_distill_dit

    with pytest.raises(common.OutputConflict):
        export(dit_weights=None, output=common.UNIFIED_DISTILL_WEIGHTS_PATH)
    with pytest.raises(common.OutputConflict):
        export(output=common.UNIFIED_WEIGHTS_PATH)
    alias = tmp_path / "old.npz"
    alias.symlink_to(record_distill_dit.REFERENCE)
    monkeypatch.setattr(sys, "argv", ["record", "--weights-dir", str(tmp_path), "--out", str(alias)])
    with pytest.raises(SystemExit, match="2"):
        record_distill_dit.main()
    # 旧参考仍是独立文件时也不能通过旧路径写入第二份参考。
    monkeypatch.setattr(record_distill_dit, "MOCK_DIR", tmp_path)
    legacy = tmp_path / "dit_distill.npz"
    legacy.write_bytes(b"local")
    monkeypatch.setattr(sys, "argv", ["record", "--out", str(legacy)])
    with pytest.raises(SystemExit, match="2"):
        record_distill_dit.main()
    assert legacy.read_bytes() == b"local"
    monkeypatch.setattr(sys, "argv", ["export", "--dit-weights", str(tmp_path / "experiment")])
    with pytest.raises(SystemExit, match="2"):
        export_weights.main()
