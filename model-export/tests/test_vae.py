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
    assert cfg.hop_length == 1764  # prod([2, 3, 6, 7, 7])
    assert cfg.latent_dim == 64
    assert cfg.sample_rate == 44100


def test_roundtrip_shapes():
    """T samples → T/1764 latent 帧 → T samples（pad 到 1764 倍数）。"""
    vae = make_model()
    vae.eval()

    for t in (1764, 153609, 7056 * 3):
        audio = torch.randn(1, t)
        z = vae.encode(audio, 44100)
        assert z.shape == (1, 64, -(-t // 1764)), f"T={t}: z.shape={z.shape}"

        y = vae.decode(z)
        assert y.shape == (1, 1, z.shape[-1] * 1764), f"T={t}: y.shape={y.shape}"
        assert y.min() >= -1.0 and y.max() <= 1.0  # 末层 Tanh


def test_encode_is_deterministic():
    """encode 取 mu（无重参数化采样），同输入两次结果一致。"""
    vae = make_model()
    audio = torch.randn(1, 1764 * 2)
    assert torch.equal(vae.encode(audio, 44100), vae.encode(audio, 44100))


def test_causal_conv_length():
    """CausalConv1d 只左补零：输出长度 = 输入长度 + 右侧 pad 后不变。"""
    from vae.layers import CausalConv1d

    conv = CausalConv1d(1, 1, kernel_size=7, padding=3)
    x = torch.randn(1, 1, 100)
    assert conv(x).shape == x.shape


def test_causal_transpose_conv_length():
    from vae.layers import CausalTransposeConv1d

    for stride in (2, 3, 6, 7):  # 含 1.5 decoder_rates 的奇数 stride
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
    y = vae.decode(torch.zeros(1, 64, 12))
    assert y.shape == (1, 1, 12 * 1764)


def test_streaming_window():
    import pytest
    from tools.common import decode_window

    vae = make_model().eval()
    z = torch.randn(1, 64, 12)
    expected = vae.decode(z).flatten()[-7056:]
    torch.testing.assert_close(decode_window(vae, z, 7056), expected)
    with pytest.raises(ValueError, match="流式窗口"):
        decode_window(vae, z[..., :6], 7056)
