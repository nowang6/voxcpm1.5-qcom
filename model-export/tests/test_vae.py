"""AudioVAE 独立实现测试。

不依赖权重文件：结构/shape 测试用随机初始化跑通全链路；
权重与 mock 数据存在时，额外验证加载与因果性。
"""

from pathlib import Path

import torch
from tools.common import WEIGHTS_DIR
from vae import AudioVAE, AudioVAEConfig

ROOT = Path(__file__).resolve().parent.parent


def make_model() -> AudioVAE:
    torch.manual_seed(0)
    return AudioVAE(AudioVAEConfig())


def test_config_defaults():
    cfg = AudioVAEConfig()
    assert cfg.hop_length == 640  # prod([2, 5, 8, 8])
    assert cfg.latent_dim == 64
    assert cfg.sample_rate == 16000


def test_roundtrip_shapes():
    """T samples → T/640 latent 帧 → T samples（pad 到 640 倍数）。"""
    vae = make_model()
    vae.eval()

    for t in (640, 55726, 1280 * 3):
        audio = torch.randn(1, t)
        z = vae.encode(audio, 16000)
        assert z.shape == (1, 64, -(-t // 640)), f"T={t}: z.shape={z.shape}"

        y = vae.decode(z)
        assert y.shape == (1, 1, z.shape[-1] * 640), f"T={t}: y.shape={y.shape}"
        assert y.min() >= -1.0 and y.max() <= 1.0  # 末层 Tanh


def test_encode_is_deterministic():
    """encode 取 mu（无重参数化采样），同输入两次结果一致。"""
    vae = make_model()
    audio = torch.randn(1, 640 * 2)
    assert torch.equal(vae.encode(audio, 16000), vae.encode(audio, 16000))


def test_causal_conv_length():
    """CausalConv1d 只左补零：输出长度 = 输入长度 + 右侧 pad 后不变。"""
    from vae.layers import CausalConv1d

    conv = CausalConv1d(1, 1, kernel_size=7, padding=3)
    x = torch.randn(1, 1, 100)
    assert conv(x).shape == x.shape


def test_causal_transpose_conv_length():
    from vae.layers import CausalTransposeConv1d

    for stride in (2, 5, 8):
        deconv = CausalTransposeConv1d(1, 1, kernel_size=2 * stride, stride=stride,
                                       padding=(stride + 1) // 2, output_padding=stride % 2)
        t_in = 10
        t_out = deconv(torch.randn(1, 1, t_in)).shape[-1]
        assert t_out == t_in * stride, f"stride={stride}: {t_in} → {t_out}"


def test_load_exported_weights():
    """有统一权重时：decoder 从 unified.safetensors strict 加载并可解码。"""
    from tools.common import UNIFIED_WEIGHTS_PATH

    if not UNIFIED_WEIGHTS_PATH.exists():
        import pytest

        pytest.skip("权重未导出，先运行 `python -m tools.export_weights`")

    vae = AudioVAE.from_weights(WEIGHTS_DIR)
    assert not vae.training
    for p in vae.decoder.parameters():
        assert p.dtype == torch.float32
    y = vae.decode(torch.zeros(1, 64, 6))
    assert y.shape == (1, 1, 6 * 640)
