#!/usr/bin/env python
"""用真实 mock 数据（assets/mock，由本仓 main.py 经 VoxCPM1.5 原仓实现录制）串联本仓独立实现：
UnifiedCFM(DiT) + AudioVAE Decoder 统一推理。

两步验证：

1. sanity 门槛（隔离 VAE）：原仓录制的流式解码窗口 window_*.npz 直接送本仓
   AudioVAE 解码，尾部拼接，与 reference.wav 对拍（阈值 1e-2）。此步不含
   DiT，用于在 loader/权重变动后单独拦截 VAE 侧错误，FAIL 则提前退出。
2. 全链路（DiT→VAE）：每帧用捕获的 mu/cond/x0 跑本仓 sample_patch 采样出
   latent patch（euler + CFG 双分支 + CFG-Zero*），重建 P×3 帧流式窗口（P=patch_size；
   初始 2P 帧上下文取自 window_0000 前缀 = 2 个 prompt 尾 patch），再送本仓
   AudioVAE 解码拼接成完整音频 → assets/out/unified_replay.wav。
   原仓推理为 bf16/CUDA，本仓为 fp32/CPU，latent 偏差为 bf16 舍入量级，
   只报告数值差异（latent cos / 波形相关），不作硬阈值判定，产出音频供试听。

用法: python -m tools.replay_mock
"""

from __future__ import annotations

import json

import numpy as np
import soundfile as sf
import torch
from dit import VoxCPMLocDiT, sample_patch
from lm.prefill import STREAMING_PREFIX_LEN
from vae import AudioVAE

from tools.common import ASSETS, MOCK_DIR, decode_window, read_manifest

MANIFEST_PATH = MOCK_DIR / "manifest.json"
OUT_DIR = ASSETS / "out"
OUT_WAV = OUT_DIR / "unified_replay.wav"

# sanity 两侧均为 fp32，但原仓在 CUDA、本仓在 CPU 跑 VAE 解码，卷积/上采样多级
# 链路的求和顺序差异被 Snake 非线性放大，实测 max|Δ| ≈ 2.2e-3（≈ -53 dB，不可闻）；
# 阈值取 1e-2 仅拦截真正的实现错误
SANITY_PASS_THRESHOLD = 1e-2


def decode_streaming(vae: AudioVAE, windows: list[torch.Tensor], patch_len: int) -> np.ndarray:
    """流式解码：每步取窗口输出尾部 patch_len 采样拼接（与原仓流式口径一致）。"""
    chunks = [decode_window(vae, z, patch_len) for z in windows]
    return torch.cat(chunks).cpu().numpy()


def main() -> None:
    device = "cpu"
    manifest = read_manifest()
    patch_len: int = manifest["patch_len_samples"]
    sr: int = manifest["sample_rate"]
    n_frames: int = manifest["num_frames"]
    print(f"mock 目录: {MOCK_DIR}（{n_frames} 帧, patch={patch_len} 采样 @ {sr} Hz）")

    ref_wav, ref_sr = sf.read(MOCK_DIR / "reference.wav", dtype="float32")
    assert ref_sr == sr

    ref_windows = [
        torch.from_numpy(np.load(MOCK_DIR / w["file"])["z"]).to(device)
        for w in manifest["windows"]
    ]
    if not n_frames or len(ref_windows) != n_frames or len(manifest["frames"]) != n_frames:
        raise ValueError("录制帧与流式窗口数不一致或为空，请检查 mock")
    if manifest["prefill"]["streaming_prefix_len"] != STREAMING_PREFIX_LEN:
        raise ValueError("录制窗口长度与推理配置不一致，请检查 mock")

    print(f"加载独立 AudioVAE + VoxCPMLocDiT（device={device}）…")
    vae = AudioVAE.from_weights(ASSETS / "weights", device=device)
    dit = VoxCPMLocDiT.from_weights(ASSETS / "weights", device=device)

    # ---------------- sanity：捕获窗口 → 本仓 VAE（隔离 DiT） ----------------
    wav_sanity = decode_streaming(vae, ref_windows, patch_len)
    n = min(len(ref_wav), len(wav_sanity))
    sanity_diff = float(np.abs(ref_wav[:n] - wav_sanity[:n]).max())
    sanity_status = "PASS" if sanity_diff <= SANITY_PASS_THRESHOLD else "FAIL"
    print(f"[sanity] VAE 窗口重放: max|Δ| vs reference.wav = {sanity_diff:.3e} → {sanity_status}")
    if sanity_status == "FAIL":
        manifest["replay"] = {"sanity_max_diff": sanity_diff, "sanity_status": sanity_status}
        MANIFEST_PATH.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        raise SystemExit(f"sanity 门槛未过（阈值 {SANITY_PASS_THRESHOLD:g}），请检查 VAE 权重/loader")

    # ---------------- 全链路：捕获 mu/cond/x0 → 本仓 DiT → 本仓 VAE ----------
    latents_ours: list[torch.Tensor] = []
    cos_min, diff_max = 1.0, 0.0
    for frame in manifest["frames"]:
        cap = np.load(MOCK_DIR / frame["file"])
        mu = torch.from_numpy(cap["mu"]).to(device)
        cond = torch.from_numpy(cap["cond"]).to(device)
        x0 = torch.from_numpy(cap["x0"]).to(device)
        latent_ref = torch.from_numpy(cap["latent_ref"]).to(device)

        latent = sample_patch(
            dit, mu=mu, cond=cond, patch_size=x0.shape[-1],
            n_timesteps=manifest["n_timesteps"], cfg_value=manifest["cfg_value"],
            sway_sampling_coef=manifest.get("sway_sampling_coef", 1.0),
            use_cfg_zero_star=frame["use_cfg_zero_star"], x0=x0,
        )
        latents_ours.append(latent)

        cos = float(torch.nn.functional.cosine_similarity(
            latent.reshape(-1), latent_ref.reshape(-1), dim=0
        ))
        diff = float((latent - latent_ref).abs().max())
        cos_min, diff_max = min(cos_min, cos), max(diff_max, diff)
        if frame["index"] % 40 == 0:
            print(f"  [chain] frame {frame['index']:4d}: latent cos = {cos:.6f}, max|Δ| = {diff:.3e}")

    # 重建流式窗口：window_i = [context, patch_i-1, patch_i] 的最后 P×S 帧
    # （P=patch_size，S=streaming_prefix_len；上下文 = 首个捕获窗口的前 (S-1)×P 帧 = 2 个 prompt 尾 patch）
    p = int(manifest["patch_size"])
    s = STREAMING_PREFIX_LEN
    context = ref_windows[0][..., : p * (s - 1)]
    latents_flat = torch.cat([context, *latents_ours], dim=-1)
    our_windows = [latents_flat[..., p * i : p * i + p * s] for i in range(n_frames)]

    wav_out = decode_streaming(vae, our_windows, patch_len)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sf.write(OUT_WAV, wav_out, sr)

    n = min(len(ref_wav), len(wav_out))
    wav_diff = float(np.abs(ref_wav[:n] - wav_out[:n]).max())
    corr = float(np.corrcoef(ref_wav[:n], wav_out[:n])[0, 1])
    print(f"[chain] DiT + VAE 全链路: latent cos 最小值 = {cos_min:.6f}, latent max|Δ| = {diff_max:.3e}")
    print(f"[chain] 波形 max|Δ| vs reference.wav = {wav_diff:.3e}, Pearson 相关 = {corr:.6f}（bf16 漂移，不设硬阈值）")
    print(f"产物: {OUT_WAV}（{len(wav_out) / sr:.2f} s）")

    manifest["replay"] = {
        "sanity_max_diff": sanity_diff,
        "sanity_threshold": SANITY_PASS_THRESHOLD,
        "sanity_status": sanity_status,
        "chain_latent_cos_min": cos_min,
        "chain_latent_max_diff": diff_max,
        "chain_wav_max_diff": wav_diff,
        "chain_wav_pearson": corr,
        "output": "assets/out/unified_replay.wav",
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
