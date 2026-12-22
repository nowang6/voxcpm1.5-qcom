"""参考缓存和在线 SIM 共用的 WAV 读取路径。"""

import soundfile as sf
import torch
import torchaudio


def load_speaker_wav(path, sample_rate=16000):
    audio, fs = sf.read(path)
    if audio.ndim > 1:
        audio = audio[:, 0]
    wav = torch.tensor(audio, dtype=torch.float32).unsqueeze(0)
    return wav if fs == sample_rate else torchaudio.functional.resample(wav, fs, sample_rate)
