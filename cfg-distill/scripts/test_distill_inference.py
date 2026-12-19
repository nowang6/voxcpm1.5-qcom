#!/usr/bin/env python3
"""CFG 蒸馏推理对比：基线（教师 + CFG 双前向 Euler） vs 蒸馏学生（单前向/步）。

基线：原始权重，solve_euler + CFG（每步 2 次 DiT 前向）。
蒸馏：加载蒸馏后的 cfg_mlp 权重，distill_solver（每步 1 次前向），
CFG 已烘焙进 w 嵌入（推理 cfg_value 须等于训练时的 w）。

``--dit_weights ""``：不加载学生权重，只切换到 distill_solver。官方权重缺 cfg_mlp 时
loader 零初始化补齐，此时学生输出 == 教师条件分支，等价于 cfg_value=1.0 的基线
（仅差基线路径的首步零初始化），用于训练前核对推理接线。

用法:
  # 有学生权重时的基线 vs 蒸馏对比
  python scripts/test_distill_inference.py \
      --model_path /data/models/VoxCPM1.5 \
      --dit_weights /data/models/voxcpm1.5-0.5b-distill/k12_single_v1/final/model.safetensors
  # 训练前的接线冒烟（零初始化学生，带克隆提示）
  python scripts/test_distill_inference.py --dit_weights "" --cfg_value 1.0 \
      --prompt_wav ref.wav --prompt_text "参考音频对应的文本。"
"""
import argparse
import time
from pathlib import Path

import numpy as np
import soundfile as sf


def run_case(name, tts, text, timesteps, cfg_value, out_dir, sample_rate, seed=42, prompt=None):
    """跑一个推理 case：计时、落盘 wav、返回统计。``prompt`` 为 (wav_path, text) 或 None。"""
    kwargs = {}
    if prompt:
        kwargs = {"prompt_wav_path": prompt[0], "prompt_text": prompt[1]}
    t0 = time.time()
    wav = tts.generate(
        text=text,
        cfg_value=cfg_value,
        inference_timesteps=timesteps,
        seed=seed,
        **kwargs,
    )
    elapsed = time.time() - t0
    dur = len(wav) / sample_rate
    rtf = elapsed / dur
    peak = float(np.abs(wav).max()) if len(wav) else 0.0
    path = out_dir / f"{name}.wav"
    sf.write(path, wav, sample_rate)
    print(
        f"{name:>18}: {timesteps:>2} steps | gen {elapsed:6.2f}s | audio {dur:5.2f}s "
        f"| RTF {rtf:5.3f} | peak {peak:.3f} -> {path}"
    )
    return {"name": name, "elapsed": elapsed, "dur": dur, "rtf": rtf, "peak": peak}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", default="/data/models/VoxCPM1.5")
    p.add_argument("--dit_weights", default="/data/models/voxcpm1.5-0.5b-distill/k12_single_v1/final/model.safetensors",
                   help="蒸馏 DiT 权重（estimator 裸键名 safetensors）；传空串则不加载，只切换到 distill_solver")
    p.add_argument("--text", default="VoxCPM蒸馏测试：把每步两次前向压缩为单次前向，推理速度提升一倍。")
    p.add_argument("--out_dir", default="/data/models/voxcpm1.5-0.5b-distill/test_out")
    p.add_argument("--cfg_value", type=float, default=2.0, help="须等于蒸馏训练时的 w")
    p.add_argument("--prompt_wav", default=None, help="可选：克隆提示音频（任意采样率，内部 soxr 重采样）")
    p.add_argument("--prompt_text", default=None, help="提示音频对应文本（与 --prompt_wav 成对）")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    prompt = None
    if args.prompt_wav is not None or args.prompt_text is not None:
        if not (args.prompt_wav and args.prompt_wav.strip() and args.prompt_text and args.prompt_text.strip()):
            p.error("--prompt_wav 与 --prompt_text 必须成对提供且不能为空")
        prompt = (args.prompt_wav, args.prompt_text)

    from voxcpm import VoxCPMTTS

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"loading base model from {args.model_path} ...")
    tts = VoxCPMTTS(args.model_path, optimize=False)  # 必须关 torch.compile，否则热身后换权重行为不可控
    sample_rate = tts.tts_model.sample_rate

    # ---- 基线：教师权重 + CFG euler（每步 2 次前向） ----
    baseline = run_case("baseline_10step", tts, args.text, 10, args.cfg_value, out_dir, sample_rate,
                        args.seed, prompt)

    # ---- 加载蒸馏 DiT 权重并接线蒸馏求解器 ----
    if args.dit_weights:
        from safetensors.torch import load_file

        sd = load_file(args.dit_weights)
        missing, unexpected = tts.tts_model.feat_decoder.estimator.load_state_dict(sd, strict=False)
        print(f"loaded distilled DiT from {args.dit_weights}: missing={len(missing)} unexpected={len(unexpected)}")
        if missing or unexpected:
            raise RuntimeError(f"distilled weight mismatch: missing={missing[:5]} unexpected={unexpected[:5]}")
    else:
        print("no --dit_weights: keeping official DiT with zero-init cfg_mlp (== teacher conditional branch)")
    tts.tts_model.feat_decoder.use_distill_solver = True
    # CFG 蒸馏（阶段 1）学生恒以 dt=0 训练，推理必须传 dt=0（dt 嵌入未训练）
    tts.tts_model.feat_decoder.distill_use_dt = False

    d10 = run_case("distill_10step", tts, args.text, 10, args.cfg_value, out_dir, sample_rate,
                   args.seed, prompt)

    print("\n=== summary（每 patch 的 DiT 前向次数） ===")
    print(f"baseline 10 steps x CFG(2x) = 20 forwards/patch: RTF {baseline['rtf']:.3f}")
    print(
        f"distill  10 steps x 1 fwd   = 10 forwards/patch: RTF {d10['rtf']:.3f}  "
        f"({baseline['rtf'] / d10['rtf']:.2f}x)"
    )


if __name__ == "__main__":
    main()
