#!/usr/bin/env python
"""prompt 特征提取：prompt wav → prompt_feat [T_a,4,64] npz（供端侧 tts-bin
--prompt-feat）。

链路对齐原仓 VoxCPM1.5（不降噪、不规整）：
    voxcpm/model/voxcpm.py::_read_prompt
        sf.read(dtype=float32, always_2d=True) → 多声道取均值 → soxr.resample 到 44.1 kHz
    voxcpm/model/voxcpm.py::build_prompt_cache
        左 pad 到 patch_len = patch_size(4) × chunk_size(1764) = 7056 的整数倍
        → 原仓 AudioVAE.encode（audiovae.pth，fp32）→ view(64,-1,4).permute(1,2,0)
        → prompt_feat [T_a,4,64] fp32

产物（写入 --out-dir，默认 CV3-Eval/results/voxcpm1.5_q4_ts/zero_shot/）：
  prompt_feats/<uttid>.npz   每条的参考音色 latent（tts-bin --prompt-feat 直接消费）
  eval_manifest.tsv          uttid \\t prompt_text \\t text（设备端批量推理清单）

自检（--self-check）：对仓库根 assets/zero_shot_prompt.wav 走同一管线，与
assets/mock/prefill.npz["prompt_feat"] 对拍（该资产即此 wav 经同一链路录制，
录制侧在 CUDA 上以 bf16 落盘；自检须用与录制相同的 --device 才能逐位一致）。

运行（本仓 .venv，工作目录 = model-export/）：
    python -m tools.extract_prompt_feat --self-check   # 先自检
    python -m tools.extract_prompt_feat                # 全量提取
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr
import torch
from dit import DitConfig
from vae import AudioVAEConfig

from tools.common import AUDIOVAE_PTH, MOCK_DIR, load_orig_audio_vae_module, read_manifest, validate_prompt

CV3_EVAL = Path(os.environ.get("CV3_EVAL", Path.home() / "code/CV3-Eval")).expanduser()
DATA_DIR = CV3_EVAL / "data" / "zero_shot"
DEFAULT_OUT_DIR = CV3_EVAL / "results" / "voxcpm1.5_q4_ts" / "zero_shot" / "zh"
REPO_ROOT_PROMPT_WAV = Path(__file__).resolve().parents[2] / "assets" / "zero_shot_prompt.wav"

PATCH_FRAMES = DitConfig().patch_size               # 4 个 latent 帧 / patch
SAMPLE_RATE = AudioVAEConfig().sample_rate          # 44100
HOP = AudioVAEConfig().hop_length                   # 1764
PATCH_SIZE = PATCH_FRAMES * HOP                     # 7056 采样 / patch
LATENT_DIM = AudioVAEConfig().latent_dim            # 64


def load_meta(lst_path: Path) -> dict[str, str]:
    """读 Kaldi 风格清单（uttid 内容…）为 dict。"""
    meta = {}
    with open(lst_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            utt, content = line.split(maxsplit=1)
            meta[utt] = content
    return meta


def build_vae(device: str, weights: Path = AUDIOVAE_PTH) -> torch.nn.Module:
    """原仓 AudioVAE（按文件路径加载，绕过 voxcpm 重依赖链）+ audiovae.pth 全量权重（fp32）。"""
    orig_mod = load_orig_audio_vae_module()
    vae = orig_mod.AudioVAE()
    payload = torch.load(weights, map_location="cpu", weights_only=True)
    vae.load_state_dict(payload["state_dict"], strict=True)
    vae.eval().to(device)
    return vae


def read_prompt(wav_path: str) -> tuple[torch.Tensor, int]:
    """对齐原仓 _read_prompt：soundfile 读 float32 → 声道均值 → [1,T]，返回 (audio, src_sr)。

    重采样交给调用方按目标采样率决定（与原仓 `if sr != self.sample_rate` 一致）。
    """
    audio, sr = sf.read(wav_path, dtype="float32", always_2d=True)
    if not len(audio):
        raise ValueError(f"Prompt audio is empty: {wav_path}")
    audio = audio.mean(axis=1)
    return torch.from_numpy(audio).unsqueeze(0), sr


def extract_prompt_feat(vae: torch.nn.Module, wav_path: str, device: str) -> torch.Tensor:
    """wav → prompt_feat [T_a,4,64] fp32，对齐原仓 _read_prompt + build_prompt_cache。"""
    audio, sr = read_prompt(wav_path)
    if sr != SAMPLE_RATE:
        audio = torch.from_numpy(soxr.resample(audio.squeeze(0).numpy(), sr, SAMPLE_RATE)).unsqueeze(0)

    patch_len = PATCH_SIZE
    if audio.size(1) % patch_len != 0:
        # 左 pad：有效音频保持在序列末尾（与原仓一致）
        padding_size = patch_len - audio.size(1) % patch_len
        audio = torch.nn.functional.pad(audio, (padding_size, 0))

    with torch.no_grad():
        audio_feat = vae.encode(audio.to(device), SAMPLE_RATE).cpu()
    audio_feat = audio_feat.view(LATENT_DIM, -1, PATCH_FRAMES).permute(1, 2, 0)  # (T_a, 4, 64)
    return audio_feat.float()


def self_check(vae: torch.nn.Module, device: str) -> None:
    """仓库根 assets/zero_shot_prompt.wav 走完整管线，对拍 assets/mock/prefill.npz。"""
    prefill = np.load(MOCK_DIR / "prefill.npz")
    ref = prefill["prompt_feat"]  # 录制时 bf16 落盘（读回为 bf16 精度的 fp32）

    feat = extract_prompt_feat(vae, str(REPO_ROOT_PROMPT_WAV), device).numpy()
    validate_prompt(torch.from_numpy(ref), read_manifest())
    validate_prompt(torch.from_numpy(feat))
    assert feat.shape == ref.shape, f"形状不一致: {feat.shape} vs {ref.shape}"

    feat_bf16 = torch.from_numpy(feat).bfloat16().float().numpy()
    max_diff = float(np.abs(feat_bf16 - ref).max())
    max_diff_fp32 = float(np.abs(feat - ref).max())
    print(f"[self-check] prompt_feat {feat.shape} vs prefill.npz: "
          f"bf16 口径 max|Δ| = {max_diff:.3e}（fp32 口径 {max_diff_fp32:.3e}）")
    if max_diff <= 1e-6:
        print("[self-check] PASS")
    else:
        print("[self-check] FAIL")
        sys.exit(1)


def main() -> None:
    parser = argparse.ArgumentParser(description="prompt 特征提取")
    parser.add_argument("--data-dir", default=str(DATA_DIR))
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--lang", default="zh", help="CV3-Eval 子集（zh/en/hard_zh/hard_en/…）")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--self-check", action="store_true", help="只跑 mock 对拍自检")
    parser.add_argument("--limit", type=int, default=0, help="只提取前 N 条（冒烟用）")
    args = parser.parse_args()

    device = args.device
    print(f"加载原仓 AudioVAE（device={device}，{SAMPLE_RATE} Hz，patch {PATCH_SIZE} 采样）…")
    vae = build_vae(device)

    if args.self_check:
        self_check(vae, device)
        return

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    text_map = load_meta(data_dir / args.lang / "text")
    prompt_text_map = load_meta(data_dir / args.lang / "prompt_text")
    prompt_wav_map = load_meta(data_dir / args.lang / "prompt_wav.scp")

    uttids = sorted(text_map, key=lambda u: int(u.rsplit("_", 1)[1]))
    if args.limit > 0:
        uttids = uttids[: args.limit]

    feats_dir = out_dir / "prompt_feats"
    feats_dir.mkdir(parents=True, exist_ok=True)

    for i, utt in enumerate(uttids, 1):
        wav_path = CV3_EVAL / prompt_wav_map[utt]
        feat = extract_prompt_feat(vae, str(wav_path), device)
        validate_prompt(feat)
        np.savez(feats_dir / f"{utt}.npz", prompt_feat=feat.numpy())
        print(f"[{i}/{len(uttids)}] {utt} prompt_feat {tuple(feat.shape)}", flush=True)

    manifest_path = out_dir / "eval_manifest.tsv"
    with open(manifest_path, "w", encoding="utf-8") as f:
        for utt in uttids:
            f.write(f"{utt}\t{prompt_text_map[utt]}\t{text_map[utt]}\n")

    print(f"完成：{len(uttids)} 条 → {feats_dir}")
    print(f"清单 → {manifest_path}")


if __name__ == "__main__":
    main()
