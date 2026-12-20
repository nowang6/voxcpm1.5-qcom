#!/usr/bin/env python
"""文本 → 语音端到端工具（阶段①~⑤' 统一管线，无 mock）。

链路（对齐 VoxCPM1.5 voxcpm.py 的 generate 主路径）：

    文本 tokenize（lm/tokenizer.py，与原仓 wrapper 逐位一致）
      → build_prefill_inputs（text_token + [101] + zeros；feat = zeros ⊕ prompt latent）
      → PromptPrefill（⑤'：base_lm/residual_lm 全序列因果 + 双 KV cache + 末位 hidden）
      → AR 循环（真实 curr_embed 闭环，非 teacher forcing）：
            mu        = lm_to_dit_proj(lm_hidden) + res_to_dit_proj(residual_hidden)
            latent    = sample_patch(dit, mu, cond, x0)          # ② ODE+CFG
            pred_feat = latent.transpose(1,2)；cond 更新；流式解码窗口 = 尾 3 patch
            stop      = argmax(stop_head(SiLU(stop_proj(lm_hidden))))==1 且 i>min_len
            curr_embed = enc_to_lm_proj(feat_encoder(pred_feat))  # ⑤ 真实反馈
            ③ base_lm 单步（fsq 后作 lm_hidden）→ ④ residual_lm 单步
      → ① AudioVAE 流式解码（窗口尾部 patch_len 采样拼接）→ wav

参考音色：assets/mock/prefill.npz 的 prompt_feat（tools/record_mock 对原仓
真实推理录制的 prompt latent，原仓 1.5 不降噪；非 mock）。⑥ AudioVAE Encoder
暂缓，故不支持任意参考 wav。

噪声来源：默认 torch.Generator(--seed) 现采；--x0-dir 时逐帧取录制
captures/frame_XXXX.npz 的 x0（钉住噪声 = M5 串联验证：真实 prefill +
真实 ⑤ 闭环 + 录制噪声，超出录制帧数后回退现采）。

对比口径：与 reference.wav 的 Pearson 仅为参考级指标——原仓 x0 由
CUDA bf16 RNG 产生，同 seed 不可逐位复现；自由运行另有 AR 混沌放大
（见根 README 对 ⑤ 闭环发散的定性）。硬指标见 tools.verify 腿 6。

文本需已归一化（数字读法等），本工具不做 wetext normalize。

用法:
    python -m tools.tts --text "……" [--seed 0] [--output assets/out/tts.wav]
    python -m tools.tts --x0-dir assets/mock/captures --reference assets/mock/reference.wav \
        --output assets/out/m5_chain.wav       # M5 串联验证
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from dit import VoxCPMLocDiT, sample_patch
from dit.config import DitConfig
from dit.sampler import sample_patch_distill
from feat import FeatureEncoderStep
from lm import PromptPrefill, build_prefill_inputs
from lm.prefill import STREAMING_PREFIX_LEN
from lm.tokenizer import DEFAULT_MODEL_DIR, build_text_tokenizer
from vae import AudioVAE, AudioVAEConfig

from tools.common import ASSETS, MOCK_DIR, WEIGHTS_DIR, WEIGHTS_DISTILL_DIR, decode_window, read_manifest

MANIFEST_PATH = MOCK_DIR / "manifest.json"
OUT_DIR = ASSETS / "out"
DEFAULT_PROMPT_FEAT = MOCK_DIR / "prefill.npz"

B = 1  # 单请求


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="VoxCPM 文本→语音端到端（统一管线，无 mock）")
    parser.add_argument("--text", default=None, help="待合成文本（默认取 manifest['text']，即录制文本）")
    parser.add_argument("--prompt-text", default=None,
                        help="prompt 文本（默认取 manifest['prompt_text']；须与 prompt_feat 资产配对，勿随意改）")
    parser.add_argument("--prompt-feat", default=str(DEFAULT_PROMPT_FEAT),
                        help="参考音色 latent 资产（record_mock 产出的 prefill.npz）")
    parser.add_argument("--tokenizer-dir", default=DEFAULT_MODEL_DIR, help="tokenizer 文件目录")
    parser.add_argument("--output", default=str(OUT_DIR / "tts.wav"), help="输出 wav 路径")
    parser.add_argument("--seed", type=int, default=None, help="x0 噪声种子（默认随机）")
    parser.add_argument("--dtype", choices=("fp32", "bf16"), default="fp32",
                        help="LM/DiT 计算精度（VAE 恒 fp32，对齐原仓 audio_vae.to(float32)）")
    parser.add_argument("--timesteps", type=int, default=None, help="ODE 步数（默认 manifest 值 10）")
    parser.add_argument("--cfg", type=float, default=None, help="CFG 值（默认 manifest 值 2.0）")
    parser.add_argument("--min-len", type=int, default=2, help="最短生成帧数-1（stop 生效下限）")
    parser.add_argument("--max-len", type=int, default=4096, help="AR 步数硬上限（KV cache 容量上限）")
    parser.add_argument("--no-streaming", action="store_true", help="非流式：整段一次解码并裁掉 prompt 垫片")
    parser.add_argument("--x0-dir", default=None, help="用录制 captures 的 x0 钉住噪声（M5 串联验证模式）")
    parser.add_argument("--reference", default=None, help="参考 wav（打印 Pearson/max|Δ|，参考级指标）")
    parser.add_argument("--distill", action="store_true",
                        help="CFG 蒸馏模式：加载 weights-distill（含 cfg_mlp），每步单前向（CFG 烘焙）")
    parser.add_argument("--dump-captures", default=None,
                        help="逐帧保存蒸馏 golden 捕获集（mu/cond/x0/latent_ref，键同 record_mock），"
                                                "供端侧 --x0-dir 对拍")
    return parser.parse_args()


def rearrange_latent(patches: list[torch.Tensor]) -> torch.Tensor:
    """[b,t,p,d] patch 序列 → [b, d, t*p] latent（等价 einops rearrange）。"""
    z = torch.cat(patches, dim=1)
    b, _t, _p, d = z.shape
    return z.permute(0, 3, 1, 2).reshape(b, d, -1)


def validate_prompt(feat: torch.Tensor, manifest: dict, config: DitConfig) -> None:
    vae = AudioVAEConfig()
    if (manifest["patch_size"] != config.patch_size
            or manifest["patch_len_samples"] != config.patch_size * vae.hop_length
            or manifest["sample_rate"] != vae.sample_rate):
        raise ValueError("manifest 的 patch_size、采样点数或采样率与模型不符，请重新录制")
    shape = (config.patch_size, config.in_channels)
    if feat.ndim != 3 or feat.shape[1:] != shape or feat.shape[0] < STREAMING_PREFIX_LEN - 1:
        raise ValueError(f"prompt_feat 形状 {tuple(feat.shape)}，预期 [T_a,{shape[0]},{shape[1]}]，"
                         f"T_a 至少为 {STREAMING_PREFIX_LEN - 1}，请按 inference/README.md 重新提取")
    if not torch.isfinite(feat).all():
        raise ValueError("prompt_feat 含非有限值")


def main() -> None:
    args = parse_args()
    device = "cpu"
    manifest = read_manifest()
    text = args.text if args.text is not None else manifest["text"]
    prompt_text = args.prompt_text if args.prompt_text is not None else manifest["prompt_text"]
    patch_len: int = manifest["patch_len_samples"]
    sr: int = manifest["sample_rate"]
    n_timesteps = args.timesteps if args.timesteps is not None else manifest["n_timesteps"]
    cfg_value = args.cfg if args.cfg is not None else manifest["cfg_value"]
    sway = manifest.get("sway_sampling_coef", 1.0)
    use_cfg_zero_star = manifest.get("use_cfg_zero_star", True)
    min_len = args.min_len
    dtype = torch.float32 if args.dtype == "fp32" else torch.bfloat16

    if args.distill and abs(cfg_value - 2.0) > 1e-3:
        # w 嵌入只见过训练值 2.0（cfg_value 即 w），偏离值语义未定义
        print(f"[distill] 告警: --cfg={cfg_value} ≠ 训练 w=2.0，蒸馏模式偏离值语义未定义")
    if args.dump_captures:
        dump_dir = Path(args.dump_captures)
        dump_dir.mkdir(parents=True, exist_ok=True)

    print(f"tts: dtype={args.dtype} seed={args.seed} timesteps={n_timesteps} cfg={cfg_value}"
          f"{' distill' if args.distill else ''}")
    print(f"  prompt_text: {prompt_text}")
    print(f"  target_text: {text}")

    # ---------------- 参考音色 latent 资产（真实录制，非 mock） ----------------
    config = DitConfig(use_distill=args.distill)
    with np.load(args.prompt_feat) as prompt_npz:
        prompt_feat = torch.from_numpy(prompt_npz["prompt_feat"]).to(device)  # [T_a,P,64]
        validate_prompt(prompt_feat, manifest, config)
        if args.x0_dir is not None:
            if not {"text_token", "audio_length"}.issubset(prompt_npz.files):
                raise ValueError("--x0-dir 对拍需要同批录制的 prefill.npz")
            rec_ids = prompt_npz["text_token"]
            if int(prompt_npz["audio_length"].item()) != prompt_feat.size(0):
                raise ValueError("录制的 audio_length 与 prompt_feat 不符")
    audio_length = prompt_feat.size(0)
    print(f"  prompt latent: {tuple(prompt_feat.shape)}（来自 {Path(args.prompt_feat).name}）")

    # ---------------- 分词（与原仓 wrapper 逐位一致） ----------------
    tokenize = build_text_tokenizer(args.tokenizer_dir)
    text_token_ids = tokenize(prompt_text + text)
    target_text_length = len(tokenize(text))

    # --x0-dir 模式硬校验：输入文本/tokenizer 必须与录制完全一致，否则对比无意义
    if args.x0_dir is not None and not np.array_equal(text_token_ids, rec_ids[:len(text_token_ids)]):
        raise ValueError("--x0-dir 模式要求 --text/--prompt-text 与录制一致（tokenizer parity 失败）")

    # ---------------- 加载模型（统一权重，fp32；VAE 恒 fp32） ----------------
    print("加载 PromptPrefill + DiT + FeatureEncoder + AudioVAE（unified.safetensors）…")
    prefill = PromptPrefill.from_weights(WEIGHTS_DIR, device=device)
    if dtype != torch.float32:  # 对齐原仓 tts_model.to(lm_dtype)，audio_vae 除外
        prefill.to(dtype)
        prefill.setup_caches(batch_size=B, device=device, dtype=dtype)
    else:
        prefill.setup_caches(batch_size=B, device=device)
    if args.distill:
        # DiT 取蒸馏权重目录（cfg_mlp 经 detect_use_distill 自动切结构）；
        # LM 栈/VAE 冻结未变，仍取 base
        assert (WEIGHTS_DISTILL_DIR / "unified.safetensors").exists(), (
            f"未找到 {WEIGHTS_DISTILL_DIR / 'unified.safetensors'}，"
            "请先运行 python -m tools.export_weights --dit-weights"
        )
        dit = VoxCPMLocDiT.from_weights(
            WEIGHTS_DISTILL_DIR, config=config, device=device)
    else:
        dit = VoxCPMLocDiT.from_weights(WEIGHTS_DIR, device=device)
    feat = FeatureEncoderStep.from_weights(WEIGHTS_DIR, device=device)
    vae = AudioVAE.from_weights(WEIGHTS_DIR, device=device)  # 恒 fp32
    if dtype != torch.float32:
        dit.to(dtype)
        feat.to(dtype)

    # ---------------- ⑤' Prompt Prefill ----------------
    inputs = build_prefill_inputs(text_token_ids, prompt_feat, device=device)
    if dtype != torch.float32:  # 对齐原仓 audio_feat.to(lm_dtype)；mask 为 int32，乘法自动提升
        inputs["feat"] = inputs["feat"].to(dtype)
    t_prefill = inputs["t_prefill"]
    assert t_prefill < prefill.config.max_length, (
        f"T_prefill({t_prefill}) 超出 KV 容量 {prefill.config.max_length}"
    )
    ar_cap = prefill.config.max_length - t_prefill
    print(f"[prefill] T={t_prefill}（text={inputs['text_length']} / audio={audio_length}）")
    r = prefill.forward(**{k: inputs[k] for k in ("text_token", "text_mask", "feat", "feat_mask")})

    lm_hidden = r.lm_hidden                    # 末位（音频位，fsq 后）
    residual_hidden = r.residual_hidden
    prefix_feat_cond = r.prefix_feat_cond      # [1,P,64] prompt 末尾 patch
    pred_feat_seq = (
        list(r.context_patches.split(1, dim=1)) if r.context_patches is not None else []
    )

    context_count = len(pred_feat_seq)

    # max_len = min(按文本长度估的上限, 调用方上限)（voxcpm.py L712-714）
    effective_max = min(int(target_text_length * 6.0 + 10), args.max_len, ar_cap)
    print(f"[ar] target_text_length={target_text_length} → max_len={effective_max}")

    # ---------------- 噪声源 ----------------
    gen = torch.Generator().manual_seed(args.seed) if args.seed is not None else None
    x0_captures: list[np.ndarray] = []
    if args.x0_dir:
        x0_dir = Path(args.x0_dir)
        x0_captures = [
            np.load(f)["x0"] for f in sorted(x0_dir.glob("frame_*.npz"))
        ]
        print(f"[ar] --x0-dir: {len(x0_captures)} 帧录制噪声可用（超出后回退现采）")

    def next_x0(i: int) -> torch.Tensor:
        """第 i 帧初始噪声：优先录制 x0；dtype 对齐 mu（sampler 以 mu.dtype 为基准）。"""
        if i < len(x0_captures):
            return torch.from_numpy(x0_captures[i]).to(device=device, dtype=dtype)
        shape = (B, config.in_channels, config.patch_size)
        noise = (
            torch.randn(*shape, generator=gen) if gen is not None else torch.randn(*shape)
        ) * manifest.get("temperature", 1.0)
        return noise.to(device=device, dtype=dtype)

    # ---------------- AR 闭环（对齐 voxcpm.py L856-899） ----------------
    streaming = not args.no_streaming
    chunks: list[torch.Tensor] = []
    stop_index: int | None = None
    mu0_cos = latent0_cos = None
    mu_cos_min = latent_cos_min = 1.0
    i = 0
    for i in range(effective_max):
        # mu 拼接（④ proj，作用在 fsq 后 hidden 上）
        mu = prefill.residual.lm_to_dit_proj(lm_hidden) + prefill.residual.res_to_dit_proj(residual_hidden)

        # ② DiT 单帧采样（CFG 双分支在 sampler 内；蒸馏模式单前向、CFG 烘焙）
        x0 = next_x0(i)
        cond_in = prefix_feat_cond.transpose(1, 2).contiguous()
        if args.distill:
            latent = sample_patch_distill(
                dit, mu=mu, cond=cond_in, patch_size=x0.shape[-1],
                n_timesteps=n_timesteps, w=cfg_value,
                sway_sampling_coef=sway, x0=x0,
            )
        else:
            latent = sample_patch(
                dit, mu=mu, cond=cond_in, patch_size=x0.shape[-1],
                n_timesteps=n_timesteps, cfg_value=cfg_value,
                sway_sampling_coef=sway, use_cfg_zero_star=use_cfg_zero_star, x0=x0,
            )
        if args.dump_captures:  # 蒸馏 golden 捕获集（键与 record_mock 一致，供端侧 --x0-dir 复用）
            np.savez(
                dump_dir / f"frame_{i:04d}.npz",
                mu=mu.detach().float().cpu().numpy(),
                cond=cond_in.detach().float().cpu().numpy(),
                x0=x0.detach().float().cpu().numpy(),
                latent_ref=latent.detach().float().cpu().numpy(),
            )
        if i < len(x0_captures):  # M5 串联诊断：与录制逐帧漂移曲线
            cap = np.load(Path(args.x0_dir) / f"frame_{i:04d}.npz")
            mu_cos = float(torch.nn.functional.cosine_similarity(
                mu.float().reshape(-1), torch.from_numpy(cap["mu"]).reshape(-1), dim=0))
            latent_cos = float(torch.nn.functional.cosine_similarity(
                latent.float().reshape(-1), torch.from_numpy(cap["latent_ref"]).reshape(-1), dim=0))
            mu_cos_min = min(mu_cos_min, mu_cos)
            latent_cos_min = min(latent_cos_min, latent_cos)
            # 蒸馏模式下 latent 对 base 录制仅信息级（模型已变，无硬门槛）；mu 对拍仍有效（LM 未变）
            tag = "（distill·base-ref·仅信息级）" if args.distill else ""
            if i == 0:
                mu0_cos, latent0_cos = mu_cos, latent_cos
                print(f"  [m5] frame0: mu cos={mu0_cos:.6f}，latent cos={latent0_cos:.6f}{tag}")
            elif i % 20 == 0:
                print(f"  [m5] frame {i:4d}: mu cos={mu_cos:.6f}，latent cos={latent_cos:.6f}{tag}")

        pred_feat = latent.transpose(1, 2).to(dtype)  # [1,P,64]
        prefix_feat_cond = pred_feat
        pred_feat_seq.append(pred_feat.unsqueeze(1))  # [1,1,P,64]

        if streaming:  # 窗口 = 尾 3 patch（首窗含 prompt 垫片），解码取尾部 patch_len 采样
            z = rearrange_latent(pred_feat_seq[-STREAMING_PREFIX_LEN:])
            chunks.append(decode_window(vae, z, patch_len))

        # 停止判定（作用在本帧 fsq 后 lm_hidden 上）
        stop_logits = prefill.base.stop_head(prefill.base.stop_actn(prefill.base.stop_proj(lm_hidden)))
        if i > min_len and int(stop_logits.argmax(-1).item()) == 1:
            stop_index = i
            print(f"  [ar] frame {i}: stop 触发")
            break

        # ⑤ 真实闭环：pred_feat → curr_embed（非 teacher forcing）
        curr_embed = feat.forward_step(pred_feat)

        # ③ Base LM 单步 → fsq 后作 lm_hidden
        position_id = torch.tensor([prefill.base.base_lm.kv_cache.step()], device=device)
        out3 = prefill.base.forward_step(curr_embed, position_id)
        lm_hidden = out3["fsq_hidden"]

        # ④ Residual LM 单步
        position_id_r = torch.tensor([prefill.residual.residual_lm.kv_cache.step()], device=device)
        out4 = prefill.residual.forward_step(lm_hidden, curr_embed, position_id_r)
        residual_hidden = out4["residual_hidden"]

        if i % 20 == 0:
            print(f"  [ar] frame {i:4d}")

    n_frames = stop_index + 1 if stop_index is not None else i + 1
    stopped = stop_index is not None
    print(f"[ar] 结束：{'stop 触发' if stopped else '达到 max_len 未触发 stop'}，共 {n_frames} 帧")

    # ---------------- ① VAE 解码出 wav ----------------
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if streaming:
        wav = torch.cat(chunks).cpu().numpy()
    else:
        z_all = rearrange_latent(pred_feat_seq)
        wav = vae.decode(z_all.float()).reshape(-1).cpu().numpy()
        wav = wav[patch_len * context_count :]
    output = Path(args.output)
    sf.write(output, wav, sr)
    print(f"[wav] {output}（{len(wav) / sr:.2f} s，{len(wav)} 采样 @ {sr} Hz）")

    # ---------------- 参考级对比与 manifest 写回 ----------------
    ref_pearson = ref_max_diff = None
    if args.reference:
        ref_wav, ref_sr = sf.read(args.reference, dtype="float32")
        assert ref_sr == sr
        n = min(len(ref_wav), len(wav))
        ref_max_diff = float(np.abs(ref_wav[:n] - wav[:n]).max())
        ref_pearson = float(np.corrcoef(ref_wav[:n], wav[:n])[0, 1])
        print(f"[ref] vs {Path(args.reference).name}: max|Δ|={ref_max_diff:.3e} "
              f"Pearson={ref_pearson:.6f}（参考级，不设硬阈值）")

    result = {
        "text": text,
        "prompt_text": prompt_text,
        "dtype": args.dtype,
        "seed": args.seed,
        "x0_dir": args.x0_dir,
        "t_prefill": t_prefill,
        "frames": n_frames,
        "stopped": stopped,
        "stop_index": stop_index,
        "duration_s": len(wav) / sr,
        "mu0_cos": mu0_cos,
        "latent0_cos": latent0_cos,
        "mu_cos_min": mu_cos_min if x0_captures else None,
        "latent_cos_min": latent_cos_min if x0_captures else None,
        "reference": args.reference,
        "wav_max_diff": ref_max_diff,
        "wav_pearson": ref_pearson,
        "output": str(output),
    }
    key = f"m5_chain_{args.dtype}" if args.x0_dir else f"tts_{args.dtype}"
    if args.distill:
        key = f"m5_chain_{args.dtype}_distill" if args.x0_dir else f"tts_{args.dtype}_distill"
    manifest[key] = result
    MANIFEST_PATH.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"结果已写回 manifest[\"{key}\"]")


if __name__ == "__main__":
    main()
