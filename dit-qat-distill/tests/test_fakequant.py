"""伪量化字节级对拍：本实现 == gguf.quants == ggml 0.9.7 == ggml 0.22.0。

两份 libggml-base.so 缺失则 skip；设 DIT_QAT_REQUIRE_GGML=1 时改为 fail。
各方输入统一为先做 F16 舍入的 FP32 权重（与 model-export/tools/record_distill_dit.py:63 一致），
本实现的 quantize_* 内部自带该舍入，故直接喂原始 FP32。
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
import torch
from dit_qat import fakequant as fq
from dit_qat import ggml_ref, model
from dit_qat.env import ROOT
from gguf import GGMLQuantizationType as QT
from gguf import dequantize as gguf_dequantize
from gguf import quantize as gguf_quantize

REQUIRE_GGML = os.environ.get("DIT_QAT_REQUIRE_GGML") == "1"
QT_BY_KIND = {"q8_0": QT.Q8_0, "q4_0": QT.Q4_0}
MODELS = dict(
    map(str.strip, line.split("=", 1))
    for line in (ROOT / "config/model-defaults.env").read_text().splitlines()
    if line.strip() and not line.lstrip().startswith("#")
)
FP16_GGUF = ROOT / "models" / MODELS["CFG_FP16"]
Q4_GGUF = ROOT / "models" / MODELS["CFG_Q4"]


@pytest.fixture(scope="session")
def libs():
    if not ggml_ref.available():
        if REQUIRE_GGML:
            pytest.fail("DIT_QAT_REQUIRE_GGML=1 但 libggml-base.so 未构建")
        pytest.skip("libggml-base.so 未构建（quantization/build 与 inference/build-host）")
    return ggml_ref.load_both()


def t(w: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(w, dtype=np.float32))


def f16(w: np.ndarray) -> np.ndarray:
    return w.astype(np.float16).astype(np.float32)


def quantize(w: np.ndarray, kind: str):
    return fq.quantize_q8_0(t(w)) if kind == "q8_0" else fq.quantize_q4_0(t(w))


def dequantize(blocks, kind: str) -> np.ndarray:
    return (fq.dequantize_q8_0 if kind == "q8_0" else fq.dequantize_q4_0)(blocks).numpy()


def assert_parity(w_raw: np.ndarray, kind: str, libs, *, check_lib_bytes: bool = True, check_gguf: bool = True):
    """字节：ours == gguf == 两份 ggml；反量化：ours == gguf == 两份 ggml。返回 (blocks, bytes)。

    check_gguf=False 用于 gguf.numpy 本身偏离参考的向量（全 −0.0 块，见 V2）：此时只对拍两份 ggml，
    并断言 gguf 的字节确实不同，把第三方实现的偏差固定在测试里。
    """
    w16 = f16(w_raw)
    blocks = quantize(w_raw, kind)
    ours = fq.to_bytes(blocks, kind)
    gg = gguf_quantize(w16, QT_BY_KIND[kind])
    if check_gguf:
        assert ours == gg.tobytes(), f"gguf 字节不一致 {w16.shape} {kind}"
        ours_dq = dequantize(blocks, kind)
        assert np.array_equal(ours_dq, gguf_dequantize(gg, QT_BY_KIND[kind]))
    else:
        assert ours != gg.tobytes(), "本向量应暴露 gguf.numpy 与参考实现的差异"
        ours_dq = dequantize(blocks, kind)
    for lib in libs:
        if check_lib_bytes:
            assert ours == lib.quantize(w16, kind), f"ggml {lib.version} 字节不一致 {w16.shape} {kind}"
        assert np.array_equal(ours_dq, lib.dequantize(ours, kind, w16.size).reshape(w16.shape)), lib.version
    return blocks, ours


# ---------------------------------------------------------------- V1 / V2 零块


@pytest.mark.parametrize("sign", [1.0, -1.0], ids=["+0.0", "-0.0"])
def test_v1_v2_zero_blocks(sign, libs):
    z = np.zeros((3, 64), np.float32) * sign
    # 全 −0.0 块：gguf.numpy 取元素值得 +0.0，偏离参考（参考 max 初始化为 +0.0 不更新 → −0.0）；Q8 无此偏差
    b8, raw8 = assert_parity(z, "q8_0", libs)
    assert raw8[:2] == b"\x00\x00"  # d = +0.0
    assert all(x == 0 for x in b8.q.flatten().tolist())
    b4, raw4 = assert_parity(z, "q4_0", libs, check_gguf=(sign > 0))
    assert raw4[:2] == b"\x00\x80", "全零块 d = +0.0/−8 须为 −0.0（F16 0x8000），与零的符号无关"
    assert set(b4.nibbles.flatten().tolist()) == {0x88}, "id=0 → 0+8.5 截断为 8，低高半字节均 8"


# ----------------------------------------------- V3 Q4 首次出现的带符号最大值


def _q4_block(strong: tuple[int, float], other: tuple[int, float]) -> np.ndarray:
    rng = np.random.default_rng(3)
    x = (rng.standard_normal(32) * 0.1).astype(np.float32)
    x[strong[0]], x[other[0]] = strong[1], other[1]
    return x[None]


def test_v3_q4_first_occurrence_signed_max(libs):
    a_pos = _q4_block((3, +1.0), (20, -1.0))  # 首个绝对值最大为 +1 → d = −0.125
    a_neg = _q4_block((3, -1.0), (20, +1.0))
    _, raw_pos = assert_parity(a_pos, "q4_0", libs)
    _, raw_neg = assert_parity(a_neg, "q4_0", libs)
    assert raw_pos[:2] == b"\x00\xb0" and raw_neg[:2] == b"\x00\x30"  # F16(−0.125)=0xB000, F16(+0.125)=0x3000
    assert raw_pos != raw_neg
    nib = quantize(a_pos, "q4_0").nibbles.flatten().tolist()
    assert nib[3] & 0x0F == 0 and nib[20 - 16] >> 4 == 15  # +1·(−8)+8.5=0.5→0；−1·(−8)+8.5=16.5→15
    dq = dequantize(quantize(a_pos, "q4_0"), "q4_0")
    assert dq[0, 3] == 1.0 and dq[0, 20] == pytest.approx(-0.875)  # (q−8)·d：(0−8)(−0.125)=+1，(15−8)(−0.125)=−0.875


# ------------------------------------------------------- V4 / V5 Q8 半整数远离零


def _half_vector(sign: float) -> np.ndarray:
    # amax=254 → d=2, id=0.5 → 奇数落在精确的 .5 上
    return (sign * np.concatenate([[254.0], np.arange(1, 63, 2)])).astype(np.float32)[None]


@pytest.mark.parametrize("sign", [1.0, -1.0], ids=["pos", "neg"])
def test_v4_v5_q8_half_away_from_zero(sign, libs):
    w = _half_vector(sign)
    b, raw = assert_parity(w, "q8_0", libs)
    q = b.q.flatten().numpy()
    expected = sign * np.concatenate([[127], np.arange(1, 32)]).astype(np.int8)
    assert np.array_equal(q, expected), "roundf 半整数远离零"
    blk = fq.fp16_round(t(w)).reshape(1, 1, 32)
    half_even = torch.round(blk * 0.5).flatten().numpy().astype(np.int8)  # nearbyintf / vcvtnq 语义
    assert not np.array_equal(q, half_even), "须与半偶（inference/src/dit-requantize.cpp:84）可区分"


# -------------------------------------------------------------- V6 Q4 边界截断


def test_v6_q4_boundary_truncation(libs):
    x = np.zeros(32, np.float32)
    x[:5] = [-8.0, -7.5, 0.0, 7.49, 8.0]  # 首个 |max|=8 为 −8 → d=1, id=1
    b, raw = assert_parity(x[None], "q4_0", libs)
    assert raw[:2] == b"\x00\x3c"  # F16(1.0)=0x3C00
    nib = b.nibbles.flatten().tolist()
    assert [(nib[0] & 0x0F), (nib[1] & 0x0F), (nib[2] & 0x0F), (nib[3] & 0x0F), (nib[4] & 0x0F)] == [0, 1, 8, 15, 15]
    assert nib[0] >> 4 == 8  # 元素 16..31 全为 0 → 0+8.5 截断为 8，存高半字节


# ------------------------------------------------------------------ V7 离群值


def test_v7_outlier(libs):
    x = np.full(32, 1e-6, np.float32)
    x[0] = 1000.0
    b, _ = assert_parity(x[None], "q8_0", libs)
    q = b.q.flatten().numpy()
    assert q[0] == 127 and np.all(q[1:] == 0)
    assert np.all(dequantize(b, "q8_0")[0, 1:] == 0)


# -------------------------------------------------------------- V8 次正规尺度


@pytest.mark.parametrize("amax", [1e-6, 1e-4])
def test_v8_subnormal_scale(amax, libs):
    rng = np.random.default_rng(8)
    x = (rng.standard_normal((2, 64)) * amax).astype(np.float32)
    assert np.abs(f16(x)).max() > 0
    for kind in ("q8_0", "q4_0"):
        b, _ = assert_parity(x, kind, libs)
        dq = dequantize(b, kind)
        assert np.isfinite(dq).all()
    # amax=1e-6 时 Q8 的 d≈7.9e−9 低于 F16 最小次正规，落盘尺度为 0 → 反量化全 0
    if amax == 1e-6:
        assert np.all(dequantize(quantize(x, "q8_0"), "q8_0") == 0)


# ------------------------------------------------------- V9 Q4 倒数溢出（参考为 UB）


def test_v9_q4_inverse_overflow(libs):
    x = np.full((1, 32), 1e-40, np.float32)
    x[0, 0] = 1e-40
    b = quantize(x, "q4_0")
    ours = fq.to_bytes(b, "q4_0")
    gg = gguf_quantize(f16(x), QT.Q4_0)
    assert ours == gg.tobytes(), "与 gguf.numpy 的实际行为一致（非有限中间值转 0）"
    ours_dq = dequantize(b, "q4_0")
    for lib in libs:  # ggml 对 (int8_t)(−inf) 为 UB，只核对反量化值
        assert np.all(lib.dequantize(ours, "q4_0", 32) == 0)
    assert np.all(ours_dq == 0)


# ----------------------------------------------------------- V10 F16 舍入边界


def test_v10_fp16_rounding(libs):
    w = np.array([[1 + 2**-11, 1 + 3 * 2**-11, 65504.0, 65520.0, 2**-24, 2**-25, -0.0, 1e-8]], np.float32)
    bits = fq.fp16_round(t(w)).to(torch.float16).view(torch.int16).numpy().astype(np.uint16)
    gg_bits = gguf_quantize(w, QT.F16).view(np.uint16)
    assert np.array_equal(bits, gg_bits)
    for lib in libs:
        assert np.array_equal(bits, lib.fp32_to_fp16(w)), lib.version
        scalar = np.array([[lib.lib.ggml_fp32_to_fp16(float(v)) for v in w[0]]], np.uint16)
        assert np.array_equal(bits, scalar), lib.version
    assert bits[0, 2] == 0x7BFF and bits[0, 3] == 0x7C00  # 65504 为 F16 最大有限值；65520 溢出 → inf
    assert bits[0, 4] == 0x0001 and bits[0, 5] == 0x0000  # 2^-24 最小次正规；2^-25 半途 → 偶数 0
    assert bits[0, 6] == 0x8000 and bits[0, 7] == 0x0000


# ----------------------------------------------------------- V11 随机真实形状


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("kind", ["q8_0", "q4_0"])
def test_v11_random_real_shapes(kind, seed, libs):
    rng = np.random.default_rng(seed)
    for shape in [(1024, 64), (128, 1024), (4096, 1024), (1024, 4096), (64, 1024), (1024, 1024)]:
        w = (rng.standard_normal(shape) * 0.02).astype(np.float32)
        assert_parity(w, kind, libs)


# ------------------------------------------------- V12 真实权重 vs 两库 / 现有 GGUF


@pytest.fixture(scope="module")
def real_sd():
    if not model.DEFAULT_CKPT.exists():
        pytest.skip("默认检查点不存在")
    est = model.build_locdit()
    return model.load_checkpoint(est)


def _gguf_dit(path: Path) -> dict:
    from gguf import GGUFReader

    return {x.name[4:]: x for x in GGUFReader(str(path)).tensors if x.name.startswith("dit.")}


@pytest.mark.slow
def test_v12_real_weights_vs_ggml_and_gguf(real_sd, libs):
    w2d = {k: v for k, v in real_sd.items() if v.ndim == 2}
    assert len(w2d) == 65
    for w in w2d.values():
        for kind in ("q8_0", "q4_0"):
            assert_parity(w.numpy(), kind, libs)
    if not FP16_GGUF.exists():
        pytest.skip("fp16 GGUF 不存在")
    tensors = _gguf_dit(FP16_GGUF)
    assert len(tensors) == 91 and all(x.tensor_type.name == "F16" for x in tensors.values())
    for name, w in real_sd.items():  # 65 二维 + 26 一维 全部 F16
        assert fq.fp16_round(w).numpy().astype(np.float16).tobytes() == tensors[name].data.tobytes(), name
    if Q4_GGUF.exists():  # 默认 q4_0 的 DiT 布局 = P：21 个 L1～7 SwiGLU 为 Q8_0
        q8 = [n for n, x in _gguf_dit(Q4_GGUF).items() if x.tensor_type.name == "Q8_0"]
        assert len(q8) == 21 and all(".mlp." in n and "layers.0." not in n for n in q8)
        for n in q8:
            assert fq.to_bytes(quantize(w2d[n].numpy(), "q8_0"), "q8_0") == _gguf_dit(Q4_GGUF)[n].data.tobytes(), n


# ----------------------------------------------------------------- V13 拒绝输入


@pytest.mark.parametrize(
    "w, kind, exc",
    [
        (np.zeros((1, 64), np.float32), "q7_0", ValueError),
        (np.zeros((1, 33), np.float32), "q8_0", ValueError),
        (np.zeros((1, 33), np.float32), "q4_0", ValueError),
        (np.zeros(64, np.float32), "f16", ValueError),
        (np.full((1, 64), np.nan, np.float32), "q8_0", ValueError),
        (np.full((1, 64), np.inf, np.float32), "q4_0", ValueError),
    ],
)
def test_v13_rejects_invalid(w, kind, exc):
    with pytest.raises(exc):
        fq.fake_quant(t(w), kind)
    with pytest.raises(TypeError):
        fq.fake_quant(torch.zeros(1, 64, dtype=torch.float64), "f16")


# ----------------------------------------------------------------------- V14 STE


@pytest.mark.parametrize("kind", ["q8_0", "q4_0"])
def test_v14_ste_forward_exact_backward_identity(kind):
    w = torch.randn(64, 128, dtype=torch.float32, requires_grad=True)
    assert fq.fake_quant(w.detach(), kind).grad_fn is None
    out = fq.fake_quant_ste(w, kind)
    assert torch.equal(out, fq.fake_quant(w.detach(), kind))
    assert fq.forward_value_check(w, kind)
    g = torch.randn_like(out)
    out.backward(g)
    assert torch.equal(w.grad, g)


# ------------------------------------------- V15 固定与端侧运行时重量化的差异


def test_v15_runtime_requant_divergence():
    """inference/src/dit-requantize.cpp:147 零块写 +0.0；:84 Q8 用 nearbyintf（半偶）。本实现建模离线 _ref。"""
    raw4 = fq.to_bytes(quantize(np.zeros((1, 64), np.float32), "q4_0"), "q4_0")
    assert raw4[:2] == b"\x00\x80" != b"\x00\x00"
    w = _half_vector(1.0)
    q = quantize(w, "q8_0").q.flatten().numpy()
    half_even = torch.round(fq.fp16_round(t(w)).reshape(1, 1, 32) * 0.5).flatten().numpy().astype(np.int8)
    assert not np.array_equal(q, half_even)
