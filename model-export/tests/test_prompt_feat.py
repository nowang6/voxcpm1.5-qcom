"""prompt 特征提取边界测试（TESTING_GUIDE §6）。

用捕获输入的伪 VAE 替换原仓 AudioVAE，wav 以 FLOAT 子类型写入 tmp_path 以保持 float32 原值；
覆盖左补零、重采样后填充、双声道均值与空音频。
"""

import numpy as np
import pytest
import soundfile as sf
import soxr
import torch
from tools.extract_prompt_feat import extract_prompt_feat, read_prompt

HOP, PATCH_SIZE, FRAMES, LATENT = 1764, 7056, 4, 64


class _FakeVAE:
    """encode 记录收到的 (audio, sr)，返回 z[b, c, i] = 1000·i + c（i 为 latent 帧索引）。"""

    def __init__(self):
        self.inputs = []

    def encode(self, audio, sample_rate):
        self.inputs.append((audio.clone(), sample_rate))
        frames = audio.size(1) // HOP
        return 1000.0 * torch.arange(frames).view(1, 1, frames) + torch.arange(LATENT).view(1, LATENT, 1)


def _write_wav(path, audio, sample_rate):
    sf.write(str(path), audio, sample_rate, subtype="FLOAT")
    return str(path)


@pytest.mark.parametrize("length, pad, patches", [(7055, 1, 1), (7056, 0, 1), (7057, 7055, 2)])
def test_left_pads_to_patch_multiple_and_keeps_tail(tmp_path, length, pad, patches):
    audio = np.linspace(-0.5, 0.5, length, dtype=np.float32)
    path = _write_wav(tmp_path / "prompt.wav", audio, 44100)
    vae = _FakeVAE()

    feat = extract_prompt_feat(vae, path, "cpu")

    captured, sample_rate = vae.inputs[0]
    assert sample_rate == 44100 and captured.shape == (1, pad + length)
    assert (pad + length) % PATCH_SIZE == 0 and torch.count_nonzero(captured[0, :pad]) == 0, "左补零"
    np.testing.assert_array_equal(captured[0, pad:].numpy(), audio), "末尾原样保留"
    assert feat.shape == (patches, FRAMES, LATENT) and feat.dtype == torch.float32
    channels = np.arange(LATENT, dtype=np.float32)
    for t in range(patches):  # 布局 [T_a,4,64]：feat[t, f, c] = z[c, 4t + f]
        for f in range(FRAMES):
            np.testing.assert_array_equal(feat[t, f].numpy(), 1000.0 * (4 * t + f) + channels)


def test_stereo_prompt_averages_channels(tmp_path):
    left = np.linspace(-0.5, 0.5, PATCH_SIZE, dtype=np.float32)
    right = np.full(PATCH_SIZE, 0.25, dtype=np.float32)
    path = _write_wav(tmp_path / "stereo.wav", np.stack([left, right], axis=1), 44100)
    vae = _FakeVAE()

    audio, sample_rate = read_prompt(path)
    assert sample_rate == 44100 and audio.shape == (1, PATCH_SIZE)
    extract_prompt_feat(vae, path, "cpu")
    captured = vae.inputs[0][0][0].numpy()
    expected = (left + right) / 2
    np.testing.assert_array_equal(audio[0].numpy(), expected)
    np.testing.assert_array_equal(captured, expected)


def test_resamples_before_padding(tmp_path):
    audio = np.linspace(-0.5, 0.5, 3000, dtype=np.float32)  # 22050 Hz → 6000 采样 @ 44.1 kHz → 左补 1056
    path = _write_wav(tmp_path / "22k.wav", audio, 22050)
    vae = _FakeVAE()

    feat = extract_prompt_feat(vae, path, "cpu")

    resampled = soxr.resample(audio, 22050, 44100)
    assert len(resampled) == 6000
    captured, sample_rate = vae.inputs[0]
    pad = captured.size(1) - len(resampled)
    assert sample_rate == 44100 and captured.size(1) == PATCH_SIZE and pad == PATCH_SIZE - len(resampled)
    assert torch.count_nonzero(captured[0, :pad]) == 0, "先重采样再左补零"
    np.testing.assert_array_equal(captured[0, pad:].numpy(), resampled)
    assert feat.shape == (1, FRAMES, LATENT)


def test_rejects_empty_prompt_audio(tmp_path):
    path = _write_wav(tmp_path / "empty.wav", np.zeros((0, 1), dtype=np.float32), 44100)
    vae = _FakeVAE()
    with pytest.raises(ValueError, match="Prompt audio is empty"):
        extract_prompt_feat(vae, path, "cpu")
    assert vae.inputs == [], "空音频不得进入 VAE"
