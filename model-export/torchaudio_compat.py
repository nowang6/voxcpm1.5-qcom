"""torchaudio 2.10 音频 I/O 兼容层。

torchaudio 2.9 起把 load/save 迁移到了 TorchCodec 后端，而 TorchCodec 0.16
（torch 2.10 配套版本）与本项目锁定的 torch 2.10.0+cu128 二进制不兼容
（cu128 构建未导出 torchcodec 需要的 `torch_from_blob` 符号）。

voxcpm / zipenhancer 实际只用到 torchaudio.load、torchaudio.save 和
functional.*（resample/loudness/gain，均不涉及文件 I/O），因此这里用
soundfile 重新实现 load/save，语义对齐 torchaudio 旧的 sox_io 后端：

- load(filepath) -> (Tensor[float32, (channel, time)], sample_rate)
- save(filepath, src(channel, time), sample_rate)

使用方式：在 import voxcpm 之后、调用模型之前 `import torchaudio_compat`。
"""

from __future__ import annotations

import soundfile as sf
import torch
import torchaudio

_orig_load = torchaudio.load
_orig_save = torchaudio.save


def load(filepath, *args, **kwargs):  # noqa: ANN002, ANN003
    try:
        return _orig_load(filepath, *args, **kwargs)
    except ImportError:
        # TorchCodec 不可用（与 cu128 torch 二进制不兼容），回退到 soundfile
        data, sample_rate = sf.read(
            filepath, dtype="float32", always_2d=True
        )  # (time, channel)
        tensor = torch.from_numpy(data).T.contiguous()  # (channel, time)
        return tensor, sample_rate


def save(filepath, src, sample_rate, *args, **kwargs):  # noqa: ANN002, ANN003
    try:
        return _orig_save(filepath, src, sample_rate, *args, **kwargs)
    except (ImportError, RuntimeError):
        # 同上；RuntimeError 覆盖 torchcodec AudioEncoder 初始化失败的情况
        if isinstance(src, torch.Tensor):
            src = src.detach().cpu().numpy()
        if src.ndim == 2 and src.shape[0] < src.shape[1]:
            src = src.T  # (channel, time) -> (time, channel)
        sf.write(filepath, src, sample_rate)


def apply() -> None:
    torchaudio.load = load
    torchaudio.save = save


apply()
