#!/usr/bin/env python
"""一次性：woman.wav / man.wav → prompt_feat npz（标准管线，denoise=True）。

女声（= zero_shot_prompt.wav 同源）对拍 assets/mock/prefill.npz 自检（期望 ≈1e-6）。
产物：inference/voxcpm-mp/mock/prompt_feat_woman.npz / prompt_feat_man.npz

运行（model-export/ 下）：python -m tools.extract_dual_prompt_feat
"""

import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

from tools.common import MOCK_DIR
from tools.extract_prompt_feat import build_denoiser, build_vae, extract_prompt_feat

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "inference" / "voxcpm-mp" / "mock"

VOICES = {
    "woman": ROOT / "woman.wav",
    "man": ROOT / "man.wav",
}


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"加载原仓 AudioVAE + ZipEnhancer（device={device}）…")
    vae = build_vae(device)
    denoiser = build_denoiser()

    ref = np.load(MOCK_DIR / "prefill.npz")["prompt_feat"]

    for name, wav in VOICES.items():
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
            denoised_path = tmp.name
        denoiser.enhance(str(wav), output_path=denoised_path)
        feat = extract_prompt_feat(vae, denoised_path, device).numpy()
        out = OUT_DIR / f"prompt_feat_{name}.npz"
        np.savez(out, prompt_feat=feat)
        print(f"[{name}] {wav.name} → {out} shape={feat.shape}", flush=True)
        if name == "woman":
            # mock 资产 bf16 落盘，自检按 bf16 口径（与 tools.extract_prompt_feat.self_check 一致）
            feat_bf16 = torch.from_numpy(feat).bfloat16().float().numpy()
            diff = float(np.abs(feat_bf16 - ref).max())
            same_shape = feat.shape == ref.shape
            print(f"[woman 自检] shape 一致={same_shape} bf16 max|Δ| vs mock = {diff:.3e} "
                  f"({'PASS' if same_shape and diff <= 1e-6 else 'FAIL'})")
            if not (same_shape and diff <= 1e-6):
                sys.exit(1)


if __name__ == "__main__":
    main()
