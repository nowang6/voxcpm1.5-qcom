"""GGUF 导出测试（TESTING_GUIDE §4，G1～G7）。

目标：tools/export_gguf.py。只用临时目录与小张量；write_gguf / GGUFReader 在 G5 用真实实现，
G6、G7 用模拟的模型与提取函数隔离权重加载，并替换读回读取器以构造读回差异。
"""

import re
from types import SimpleNamespace

import gguf
import numpy as np
import pytest
import torch
from dit import DitConfig
from feat import EncConfig
from gguf import GGMLQuantizationType as QT
from lm import LmConfig
from tools import export_gguf
from tools.export_gguf import (
    export_unified,
    extract_decoder_weights,
    flatten_config,
    get_tensor_dtype,
    get_weight_norm_hook,
    process_audiovae_weights,
    write_gguf,
)
from torch.nn.utils.weight_norm import WeightNorm, weight_norm
from vae import AudioVAEConfig

VAE_PREFIX = "audio_vae.decoder"
# 官方版 579 = 112(decoder) + 87(dit) + 302(lm 系) + 78(feat 系)
GROUPS = {VAE_PREFIX: 112, "dit": 87, "base_lm": 302, "feat_encoder": 78}


# ---------------------------------------------------------------------- G1


def test_extract_decoder_weights_merges_legacy_weight_norm_without_forward():
    conv = weight_norm(torch.nn.Conv1d(3, 2, kernel_size=3, padding=1, bias=True))  # 旧式 hook 机制
    plain = torch.nn.Conv1d(2, 1, kernel_size=1, bias=False)
    vae = SimpleNamespace(
        decoder=torch.nn.Sequential(torch.nn.Identity(), conv, plain),
        encoder=torch.nn.Conv1d(1, 1, 1),
    )
    assert isinstance(get_weight_norm_hook(conv), WeightNorm)
    assert get_weight_norm_hook(plain) is None

    g = torch.tensor([2.0, 0.5]).view(2, 1, 1)  # weight_norm(dim=0) 的 g 形状为 [out, 1, 1]
    v = torch.arange(18, dtype=torch.float32).reshape(2, 3, 3) / 3 - 1  # 已知非零
    bias = torch.tensor([0.25, -0.75])
    with torch.no_grad():
        conv.weight_g.copy_(g)
        conv.weight_v.copy_(v)
        conv.bias.copy_(bias)
        plain.weight.fill_(0.1)
    merged = extract_decoder_weights(vae)  # 修改参数后不 forward，直接提取

    assert set(merged) == {f"{VAE_PREFIX}.1.weight", f"{VAE_PREFIX}.1.bias", f"{VAE_PREFIX}.2.weight"}
    expected = g * v / v.reshape(2, -1).norm(dim=1).view(2, 1, 1)  # 按输出通道手算 g·v/‖v‖
    torch.testing.assert_close(merged[f"{VAE_PREFIX}.1.weight"], expected, rtol=0, atol=1e-6)
    assert torch.equal(merged[f"{VAE_PREFIX}.1.bias"], bias)
    assert torch.equal(merged[f"{VAE_PREFIX}.2.weight"], plain.weight), "无 weight_norm 的模块原样导出"
    assert not any(k.endswith(("weight_g", "weight_v")) or "encoder" in k for k in merged)


# ---------------------------------------------------------------------- G2 / G3 / G4


@pytest.mark.parametrize("shape", [(1, 3, 1), (1, 3)], ids=["1x3x1", "1x3"])
def test_process_audiovae_weights_reshapes_snake_alpha_in_order(shape):
    values = np.array([0.5, -1.0, 2.0], dtype=np.float16)
    weights = {
        f"{VAE_PREFIX}.1.alpha": values.reshape(shape),
        f"{VAE_PREFIX}.1.weight": np.full((2, 3), 0.25, dtype=np.float16),
        f"{VAE_PREFIX}.1.bias": np.array([7, -8], dtype=np.float16),
        f"{VAE_PREFIX}.2.alpha": values.reshape(3, 1).copy(),  # 已是 [C,1]
    }
    out = process_audiovae_weights(weights)

    assert list(out) == list(weights), "顺序不变"
    np.testing.assert_array_equal(out[f"{VAE_PREFIX}.1.alpha"], values.reshape(3, 1))
    assert out[f"{VAE_PREFIX}.1.alpha"].dtype == np.float16
    for name in (f"{VAE_PREFIX}.1.weight", f"{VAE_PREFIX}.1.bias", f"{VAE_PREFIX}.2.alpha"):
        assert out[name].shape == weights[name].shape
        np.testing.assert_array_equal(out[name], weights[name])


def test_flatten_config_types():
    cfg = {
        "a": 1, "b": True, "c": False, "d": (1, 2), "e": [1.5, 2.5], "f": None, "h": 2.5, "i": "s",
        "j": [], "k": {},
        "g": {"h": "x", "i": {"j": 2.5, "k": None}},
    }
    out = flatten_config(cfg, "p")
    assert out == {
        "p_a": 1, "p_b": 1, "p_c": 0, "p_d": [1, 2], "p_e": [1.5, 2.5], "p_h": 2.5, "p_i": "s",
        "p_g_h": "x", "p_g_i_j": 2.5, "p_j": [],
    }
    assert type(out["p_b"]) is int and type(out["p_c"]) is int, "布尔值转整数"
    assert type(out["p_d"]) is list, "元组转列表"
    assert not {"p_f", "p_k", "p_g_i_k"} & set(out), "None 与空字典省略"


def test_get_tensor_dtype_requires_float16():
    assert get_tensor_dtype(np.zeros(2, dtype=np.float16)) == QT.F16
    for dtype in (np.float32, np.float64, np.int8, np.int32, np.uint8):
        with pytest.raises(ValueError, match="float16"):
            get_tensor_dtype(np.zeros(2, dtype=dtype))


# ---------------------------------------------------------------------- G5


@pytest.mark.parametrize("distill", [False, True])
def test_gguf_roundtrip(tmp_path, distill):
    path = tmp_path / "small.gguf"
    weights = {
        "dit.in_proj.weight": np.array([[1, -0.0, 3], [-4, 5, 6]], dtype=np.float16),
        "dit.in_proj.bias": np.array([0.5, -2, 7, 0], dtype=np.float16),
    }
    write_gguf(str(path), weights, AudioVAEConfig(), DitConfig(use_distill=distill), LmConfig(), EncConfig(), "tiny")
    reader = gguf.GGUFReader(str(path))

    expected = {
        "general.architecture": "voxcpm-unified",
        "general.name": "tiny",
        "general.file_type": 1,
        "voxcpm_audio_vae_config_hop_length": 1764,
        "voxcpm_audio_vae_config_sample_rate": 44100,
        "voxcpm_audio_vae_config_depthwise": 1,
        "voxcpm_dit_config_use_distill": int(distill),
        "voxcpm_dit_config_patch_size": 4,
        "voxcpm_lm_config_max_length": 8192,
        "voxcpm_lm_config_vocab_size": 73448,
        "voxcpm_enc_config_in_dim": 64,
        **{f"voxcpm_{k}_config_head_dim": 64 for k in ("dit", "lm", "enc")},
    }
    for key, value in expected.items():
        assert reader.fields[key].contents() == value, key
    assert reader.fields["voxcpm_audio_vae_config_encoder_rates"].contents() == [2, 3, 6, 7, 7]
    assert reader.fields["voxcpm_dit_config_rms_norm_eps"].contents() == np.float32(DitConfig().rms_norm_eps)
    # LongRoPE：lm 的 short/long 两组 factor 与 dit / enc 的 short factor 各 32 项，按 FP32 比对完整数组
    for key, factors in (
        ("voxcpm_lm_config_rope_short_factor", LmConfig().rope_short_factor),
        ("voxcpm_lm_config_rope_long_factor", LmConfig().rope_long_factor),
        ("voxcpm_dit_config_rope_short_factor", DitConfig().rope_short_factor),
        ("voxcpm_enc_config_rope_short_factor", EncConfig().rope_short_factor),
    ):
        got = np.asarray(reader.fields[key].contents(), dtype=np.float32)
        assert got.shape == (32,), key
        np.testing.assert_array_equal(got, np.asarray(factors, dtype=np.float32))

    assert [t.name for t in reader.tensors] == list(weights), "张量名与顺序"
    for tensor in reader.tensors:
        arr = weights[tensor.name]
        assert tensor.tensor_type == QT.F16 and tensor.data.shape == arr.shape
        assert tensor.data.dtype == np.float16 and tensor.data.tobytes() == arr.tobytes()


# ---------------------------------------------------------------------- G6 / G7


@pytest.fixture
def fake_env(monkeypatch, tmp_path):
    """模拟导出环境：579 个单元素张量，模型加载与四个提取函数均被替换。"""
    tensors = {f"{prefix}.{i}": torch.full((1,), 0.5) for prefix, n in GROUPS.items() for i in range(n)}
    tensors.pop(f"{VAE_PREFIX}.7")
    tensors[f"{VAE_PREFIX}.7.alpha"] = torch.zeros(1, 3, 1)  # 走 alpha 形状调整
    configs = {VAE_PREFIX: AudioVAEConfig(), "dit": DitConfig(), "base_lm": LmConfig(), "feat_encoder": EncConfig()}
    monkeypatch.setattr(export_gguf, "detect_use_distill", lambda weights_dir: False)
    for cls_name, prefix in (
        ("AudioVAE", VAE_PREFIX), ("VoxCPMLocDiT", "dit"), ("BaseLMStep", "base_lm"),
        ("ResidualLMStep", "base_lm"), ("FeatureEncoderStep", "feat_encoder"),
    ):
        model = SimpleNamespace(config=configs[prefix])
        monkeypatch.setattr(export_gguf, cls_name, SimpleNamespace(from_weights=lambda *a, _m=model, **k: _m))
    def fake_extract(_model, _prefix):
        return {k: v for k, v in tensors.items() if k.startswith(_prefix)}

    for fn_name, prefix in (
        ("extract_decoder_weights", VAE_PREFIX), ("extract_dit_weights", "dit"),
        ("extract_lm_weights", "base_lm"), ("extract_feat_weights", "feat_encoder"),
    ):
        monkeypatch.setattr(export_gguf, fn_name, lambda *a, _p=prefix: fake_extract(a, _p))
    written = []
    output = tmp_path / "out" / "unified.gguf"

    def fake_write(path, weights_np, *args):
        written.append(weights_np)
        output.write_bytes(b"gguf")

    monkeypatch.setattr(export_gguf, "write_gguf", fake_write)
    (tmp_path / "unified.safetensors").write_bytes(b"")  # 存在性检查
    return SimpleNamespace(tensors=tensors, written=written, weights_dir=tmp_path, output=output)


def _export(fake_env):
    export_unified(fake_env.output, "fake", skip_info=True, weights_dir=fake_env.weights_dir)


def _install_reader(monkeypatch, fake_env, mutate):
    """替换 GGUFReader：读回结果按 mutate 变换，保留 name / data 接口。"""

    class FakeReader:
        def __init__(self, _path):
            items = [(name, arr.copy()) for name, arr in fake_env.written[0].items()]
            self.tensors = [SimpleNamespace(name=n, data=a) for n, a in mutate(items)]

    monkeypatch.setattr(export_gguf, "GGUFReader", FakeReader)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), 70000.0], ids=["nan", "inf", "finite_overflows_fp16"])
def test_export_rejects_non_finite_after_fp16_conversion(fake_env, bad):
    fake_env.tensors["dit.5"] = torch.tensor([bad], dtype=torch.float32)  # 70000 在 FP32 有限，转 fp16 溢出
    with pytest.raises(ValueError, match=re.escape("dit.5 在 fp16 转换后含非有限值")):
        _export(fake_env)
    assert fake_env.written == [] and not fake_env.output.exists(), "未调用写入函数"


def test_export_readback_passes_and_applies_alpha_reshape(fake_env, monkeypatch):
    _install_reader(monkeypatch, fake_env, lambda items: items)
    _export(fake_env)
    written = fake_env.written[0]
    assert len(written) == 579 and written[f"{VAE_PREFIX}.7.alpha"].shape == (3, 1)
    assert all(arr.dtype == np.float16 for arr in written.values())
    assert fake_env.output.exists()


def _rename_first(items):
    return [(items[0][0] + "x", items[0][1])] + items[1:]


@pytest.mark.parametrize(
    "mutate, message",
    [
        (lambda items: items[:-1], "张量数 578（期望 579）"),  # 缺一个键 → 数量校验
        (_rename_first, "张量数 579（期望 579）"),  # 同数量改名 → 名称校验
    ],
    ids=["missing", "renamed"],
)
def test_export_readback_rejects_missing_or_renamed_tensor(fake_env, monkeypatch, mutate, message):
    _install_reader(monkeypatch, fake_env, mutate)
    with pytest.raises(ValueError, match=message):
        _export(fake_env)


def test_export_readback_rejects_single_byte_change(fake_env, monkeypatch):
    def flip_one_byte(items):
        items = [(name, arr.copy()) for name, arr in items]
        items[0][1].view(np.uint8).reshape(-1)[0] ^= np.uint8(1)
        return items

    _install_reader(monkeypatch, fake_env, flip_one_byte)
    with pytest.raises(ValueError, match=re.escape(f"{VAE_PREFIX}.0 数据与写入值不一致")):
        _export(fake_env)
