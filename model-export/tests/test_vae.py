"""AudioVAE 独立实现测试。

不依赖权重文件：结构/shape 测试用随机初始化跑通全链路；
权重与 mock 数据存在时，额外验证加载与因果性。
"""

from pathlib import Path

import pytest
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


def test_decode_shapes():
    vae = make_model().eval()
    for frames in (1, 4, 12, 88):
        y = vae.decode(torch.randn(1, 64, frames))
        assert y.shape == (1, 1, frames * 1764)
        assert y.min() >= -1.0 and y.max() <= 1.0


def test_decode_is_deterministic():
    vae = make_model().eval()
    z = torch.randn(1, 64, 4)
    assert torch.equal(vae.decode(z), vae.decode(z))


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

        pytest.skip("权重未导出，先运行 `python -m tools.export_weights --official`")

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


# --------------------------------------------- 因果性：前缀一致、后缀不同（TESTING_GUIDE §6）

SPLIT = 30  # 两份输入的前 30 个采样相同，其后不同


def _prefix_pair(seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    shared = torch.randn(1, 1, SPLIT, generator=gen)
    return (
        torch.cat([shared, torch.randn(1, 1, 30, generator=gen)], dim=-1),
        torch.cat([shared, torch.randn(1, 1, 30, generator=gen)], dim=-1),
    )


@pytest.mark.parametrize("padding", [3, 7], ids=["pad3", "pad7"])
def test_causal_conv_prefix_outputs_independent_of_suffix(padding):
    """CausalConv1d 只左补零：y[i] 仅依赖 x[≤ i]，分界 SPLIT 之前的输出与后缀无关。"""
    from vae.layers import CausalConv1d

    torch.manual_seed(0)
    conv = CausalConv1d(1, 1, kernel_size=7, padding=padding)
    x1, x2 = _prefix_pair(seed=0)
    y1, y2 = conv(x1), conv(x2)

    assert y1.shape == y2.shape
    assert y1.shape[-1] == x1.shape[-1] + 2 * padding - 6, "左补 2·padding，不补右侧"
    torch.testing.assert_close(y1[..., :SPLIT], y2[..., :SPLIT], rtol=0, atol=0)
    assert not torch.equal(y1[..., SPLIT:], y2[..., SPLIT:]), "后缀确实改变输出"


@pytest.mark.parametrize("stride", [2, 3, 6, 7])
def test_causal_transpose_conv_prefix_outputs_independent_of_suffix(stride):
    """转置卷积只裁剪末尾，输入 i 最早影响输出 i·stride。"""
    from vae.layers import CausalTransposeConv1d

    torch.manual_seed(1)
    padding, output_padding = (stride + 1) // 2, stride % 2
    deconv = CausalTransposeConv1d(1, 1, kernel_size=2 * stride, stride=stride,
                                   padding=padding, output_padding=output_padding)
    x1, x2 = _prefix_pair(seed=1)
    y1, y2 = deconv(x1), deconv(x2)

    assert y1.shape == y2.shape and y1.shape[-1] == x1.shape[-1] * stride
    boundary = SPLIT * stride
    torch.testing.assert_close(y1[..., :boundary], y2[..., :boundary], rtol=0, atol=0)
    assert not torch.equal(y1[..., boundary], y2[..., boundary]), "分界点应受首个不同输入影响"
