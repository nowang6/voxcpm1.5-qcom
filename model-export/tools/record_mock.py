#!/usr/bin/env python
"""执行本仓 main.py 录制真实 mock 数据（UnifiedCFM 输入 + VAE 解码窗口 + LM 状态）。

以本仓 main.py 为入口（与原仓 VoxCPM-0.5B/main.py 仅 PROMPT_PATH 一行不同——
参考音频移至仓库根 assets/，runpy 执行；voxcpm 实现经 sys.path 首位仍取自
原仓，文本/超参以 main.py 为准，不在本文件重复维护），
通过包一层 VoxCPM.from_pretrained 在返回的 tts_model 实例上打录制钩子：

1. feat_decoder.solve_euler  → 每帧 mu / cond / 初始噪声 x0 / 参考输出 latent_ref
   （UnifiedCFM 的完整输入，供本仓独立 DiT 重放）
2. audio_vae.decode          → 每个流式解码窗口 z=[1,64,6]
   （供本仓独立 VAE 单独对拍，隔离 DiT 漂移）
3. base_lm.forward / residual_lm.forward（prefill 全序列）
   → 记录末位置 hidden（enc_last / res_last），作 AR 循环初始 lm_hidden /
   residual_hidden（末位为音频段，lm_hidden_0 = fsq(enc_last) 由重放侧计算）；
   并录全序列输入/输出（prefill_base_in / prefill_base_out / prefill_res_in /
   prefill_res_out，阶段⑤' 真实 prefill golden）
4. base_lm / residual_lm 的 kv_cache.fill_caches
   → prefill 后快照截断 KV buffer（[2,L,1,2,T_prefill,64]）与 current_length，
   供 M4 串联灌入静态 cache 从真实状态续跑
5. base_lm.forward_step / residual_lm.forward_step（AR 每步）
   → 逐步记录 input_embed / raw_hidden / res_in / residual_hidden（真实
   curr_embed 输入，M4 串联 ③④ 每帧输入，不 mock）
6. feat_encoder / enc_to_lm_proj（AR 每步 T==1 → lm_steps；prefill T>1 →
   feat_encoder_out / feat_embed，阶段⑤' golden）
7. _inference 入口（实例属性遮蔽）+ fsq_layer.forward（dim==3）
   → prefill 输入 text_token / text_mask / feat / feat_mask / 超参 与
   fsq 全序列输出 fsq_raw，落盘 prefill.npz（含 prompt_feat 参考音色
   latent 资产，tts.py 的文本→语音链路直接消费）

夹具固定种子（FIXTURE_SEED）：runpy 执行 main.py 前注入全局 RNG seed
（torch CPU/CUDA、numpy、random），main.py 本身保持与原仓零差异（仍不传
seed）。背景（2026-09-20 QA 事故）：此前每次录制 RNG 状态不同，夹具在重录
间漂移，而 L1 主验收轨的 lm_hidden 门槛是 1024 维单通道绝对极值统计，对夹具
抽取敏感——重录后在 2.0e-2 门槛附近变成掷硬币。钉住 seed 后重录间可复现，
门槛校准基准（docs/quantization-qa.md §6.1）随之固定。
reference.wav 为 main.py 输出的逐字节拷贝。

运行方式（本仓 .venv，工作目录 = model-export/）：

    cd ~/code/voxcpm-qnn/model-export
    python -m tools.record_mock

产物写入仓库根 assets/mock/。
"""

from __future__ import annotations

import os
import random
import runpy
import shutil
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from tools.common import CAPTURES_DIR, MANIFEST_PATH, MOCK_DIR, VOXCPM_REPO, write_manifest

LOCAL_ROOT = Path(__file__).resolve().parent.parent  # model-export/（main.py 与 assets 所在）
LOCAL_MAIN = LOCAL_ROOT / "main.py"
MAIN_OUTPUT_WAV = LOCAL_ROOT / "output_voxcpm_0.5b_cloned.wav"  # main.py 的输出文件名
REFERENCE_WAV = MOCK_DIR / "reference.wav"
LM_INIT_NPZ = MOCK_DIR / "lm_init.npz"
LM_STEPS_NPZ = MOCK_DIR / "lm_steps.npz"
PREFILL_NPZ = MOCK_DIR / "prefill.npz"

# main.py 顶层常量（仅写入 manifest 备查；执行时以 main.py 实际值为准，不在此覆盖）
MAIN_TEXT = (
    "迈特芯专注于端侧大模型AI协处理器芯片研发，致力于为终端及具身智能市场提供新一代高词元效率的AI端侧芯片，"
    "赋能端侧个人智能体的本地化高效运行。"
)
MAIN_PROMPT_TEXT = "希望你以后能够做得比我还好呦。"

# 夹具固定种子：runpy 前注入全局 RNG（见模块 docstring「夹具固定种子」节）。
# 取值 = 首次钉住日期，便于在 manifest 与决策记录中对照。
FIXTURE_SEED = 20260920

# AR 循环停止条件（voxcpm core.py _generate 默认）：i > min_len 且 stop_flag == 1
MIN_LEN = 2


def main() -> None:
    # 优先取原仓源码而非本仓 venv site-packages 的 voxcpm 安装副本（与工作目录无关）
    sys.path.insert(0, str(VOXCPM_REPO))
    import torchaudio_compat  # noqa: F401  torchaudio 2.10 I/O 兼容（无 torchcodec 时回退 soundfile）
    from voxcpm import VoxCPM

    MOCK_DIR.mkdir(parents=True, exist_ok=True)
    CAPTURES_DIR.mkdir(parents=True, exist_ok=True)
    for stale in CAPTURES_DIR.glob("*.npz"):
        stale.unlink()
    for stale_name in ("reference.wav", "reference_streaming.wav",  # 后者为阶段①旧格式
                       "lm_init.npz", "lm_steps.npz", "prefill.npz"):
        stale = MOCK_DIR / stale_name
        if stale.is_symlink() or stale.exists():  # is_symlink 兼容悬空软链（exists 对其为 False）
            stale.unlink()

    frames: list[dict] = []
    windows: list[dict] = []
    meta: dict = {}  # orig 钩子与 tts 元信息，由 patched_from_pretrained 填充

    # ---- LM 状态录制容器（钩子 3-6 填充，runpy 结束后落盘） -----------------
    lm_steps: dict[str, list] = {
        "input_embed": [],   # base_lm.forward_step 输入 = curr_embed_step [N,1024]
        "position": [],      # 写入位置（int）[N]
        "raw_hidden": [],    # base_lm.forward_step 输出（fsq 前）[N,1024]
        "res_in": [],        # residual_lm.forward_step 输入（fsq_hidden + curr_embed）[N,1024]
        "residual_hidden": [],  # residual_lm.forward_step 输出 [N,1024]
        "pred_feat": [],     # feat_encoder AR 步输入 [N,2,64]
        "feat_out": [],      # feat_encoder AR 步输出（enc_to_lm_proj 前）[N,1024]
        "curr_embed": [],    # enc_to_lm_proj 输出 = curr_embed [N,1024]
    }
    lm_init: dict[str, np.ndarray | int] = {}
    prefill: dict[str, np.ndarray | int | float] = {}  # 钩子 0/3/6/7 填充（阶段⑤' golden）

    def _cpu(t: torch.Tensor) -> np.ndarray:
        return t.detach().float().cpu().numpy()

    # ---- 钩子 1：录制 UnifiedCFM 每次采样的完整输入/输出 --------------------
    # 兼容原仓新旧签名：旧 (x, t_span, mu, cond) / 新 (state, time_steps,
    # condition, audio_condition)——按位置序一致映射，多余关键字透传丢弃
    def recording_solve_euler(x=None, t_span=None, mu=None, cond=None, cfg_value=1.0,
                              use_cfg_zero_star=True, **kwargs):
        x = x if x is not None else kwargs.get("state")
        t_span = t_span if t_span is not None else kwargs.get("time_steps")
        mu = mu if mu is not None else kwargs.get("condition")
        cond = cond if cond is not None else kwargs.get("audio_condition")
        latent = meta["orig_solve_euler"](
            state=x, time_steps=t_span, condition=mu, audio_condition=cond,
            cfg_value=cfg_value, use_cfg_zero_star=use_cfg_zero_star,
        )
        index = len(frames)
        file_name = f"frame_{index:04d}.npz"
        np.savez(
            CAPTURES_DIR / file_name,
            mu=mu.detach().float().cpu().numpy(),
            cond=cond.detach().float().cpu().numpy(),
            x0=x.detach().float().cpu().numpy(),
            latent_ref=latent.detach().float().cpu().numpy(),
        )
        frames.append(
            {
                "index": index,
                "file": f"captures/{file_name}",
                "mu_shape": list(mu.shape),
                "cond_shape": list(cond.shape),
                "x0_shape": list(x.shape),
                "cfg_value": cfg_value,
                "use_cfg_zero_star": use_cfg_zero_star,
                "t_span": t_span.detach().float().cpu().tolist(),
            }
        )
        return latent

    # ---- 钩子 2：录制 audio_vae.decode 的每个流式输入窗口 -------------------
    def recording_decode(z):
        index = len(windows)
        file_name = f"window_{index:04d}.npz"
        np.savez(CAPTURES_DIR / file_name, z=z.detach().float().cpu().numpy())
        windows.append({"index": index, "file": f"captures/{file_name}", "z_shape": list(z.shape)})
        return meta["orig_decode"](z)

    # ---- 钩子 3：prefill 全序列末位置 hidden（AR 循环初始 lm/residual hidden）
    #      + 全序列输入/输出（阶段⑤' prefill golden）
    def make_recording_full_forward(attr: str, key: str, in_key: str | None = None, full_key: str | None = None):
        def recording_full_forward(*args, **kwargs):
            if in_key is not None:
                inputs_embeds = kwargs.get("inputs_embeds", args[0] if args else None)
                if inputs_embeds is not None:
                    prefill[in_key] = _cpu(inputs_embeds[0])
            outputs, kv_tuple = meta[attr](*args, **kwargs)
            # prefill 是唯一的全序列调用，记录末位置（末位为音频段）
            lm_init[key] = _cpu(outputs[0, -1, :])
            if full_key is not None:
                prefill[full_key] = _cpu(outputs[0])
            return outputs, kv_tuple
        return recording_full_forward

    # ---- 钩子 5：AR 每步 base_lm / residual_lm 单步输入输出 -----------------
    def recording_base_step(*args, **kwargs):
        out = meta["orig_base_step"](*args, **kwargs)
        input_embed, position_id = args[0], args[1]
        lm_steps["input_embed"].append(_cpu(input_embed).reshape(-1))
        lm_steps["position"].append(int(position_id))
        lm_steps["raw_hidden"].append(_cpu(out).reshape(-1))
        return out

    def recording_residual_step(*args, **kwargs):
        out = meta["orig_residual_step"](*args, **kwargs)
        res_in, _position_id = args[0], args[1]
        lm_steps["res_in"].append(_cpu(res_in).reshape(-1))
        lm_steps["residual_hidden"].append(_cpu(out).reshape(-1))
        return out

    # ---- 钩子 6：AR 每步 feat_encoder / enc_to_lm_proj（真实 pred_feat→curr_embed）
    #      prefill 预填口径（T>1）另录 feat_encoder_out / feat_embed（阶段⑤' golden）
    def recording_feat_encoder(x, *args, **kwargs):
        out = meta["orig_feat_encoder"](x, *args, **kwargs)
        if x.dim() == 4 and x.shape[1] == 1:  # AR 单步口径 [b,1,P,D]；prefill 为 T>1
            lm_steps["pred_feat"].append(_cpu(x[0, 0]))  # [P,64]
            lm_steps["feat_out"].append(_cpu(out[0, 0]))  # [1024]
        elif x.dim() == 4 and x.shape[1] > 1:  # prefill 预填 [b,T,P,D]
            prefill["feat_encoder_out"] = _cpu(out[0])  # [T,1024]
        return out

    def recording_enc_to_lm_proj(x, *args, **kwargs):
        out = meta["orig_enc_to_lm_proj"](x, *args, **kwargs)
        if x.dim() == 3 and x.shape[1] == 1:  # 与 feat_encoder AR 步一一对应
            lm_steps["curr_embed"].append(_cpu(out[0, 0]))  # [1024]
        elif x.dim() == 3 and x.shape[1] > 1:  # prefill 预填
            prefill["feat_embed"] = _cpu(out[0])  # [T,1024]
        return out

    # ---- 钩子 7：fsq_layer 全序列输出（prefill 口径 [b,T,1024]；AR 单步为 [b,1024]）
    def recording_fsq(x, *args, **kwargs):
        out = meta["orig_fsq"](x, *args, **kwargs)
        if x.dim() == 3:
            prefill["fsq_raw"] = _cpu(out[0])  # [T,1024]（回混前，按 mask 回混由消费侧重建）
        return out

    # ---- 钩子 0：_inference 入口（prefill 输入与超参，实例属性遮蔽） ---------
    def recording_inference(text, text_mask, feat, feat_mask, **kwargs):
        prefill["text_token"] = text.detach()[0].cpu().numpy().astype(np.int64)
        prefill["text_mask"] = _cpu(text_mask)[0]
        prefill["feat"] = _cpu(feat)[0]
        prefill["feat_mask"] = _cpu(feat_mask)[0]
        for k, v in kwargs.items():
            if isinstance(v, bool):
                prefill[f"arg_{k}"] = int(v)
            elif isinstance(v, int | float):
                prefill[f"arg_{k}"] = v
        return meta["orig_inference"](text, text_mask, feat, feat_mask, **kwargs)

    # ---- 包一层 from_pretrained：拿到实例后打钩子 ---------------------------
    orig_from_pretrained = VoxCPM.from_pretrained  # 取出即 bound classmethod

    def patched_from_pretrained(cls, *args, **kwargs):
        model = orig_from_pretrained(*args, **kwargs)  # orig 已绑定，不再传 cls
        tts = model.tts_model
        meta["sample_rate"] = tts.sample_rate
        meta["chunk_size"] = tts.chunk_size
        meta["orig_solve_euler"] = tts.feat_decoder.solve_euler
        meta["orig_decode"] = tts.audio_vae.decode
        tts.feat_decoder.solve_euler = recording_solve_euler
        tts.audio_vae.decode = recording_decode

        # 钩子 3：prefill 全序列输出（AR 循环初始 lm/residual hidden 的真实来源）
        #          + 全序列输入/输出 golden（阶段⑤'）
        meta["orig_base_forward"] = tts.base_lm.forward
        meta["orig_res_forward"] = tts.residual_lm.forward
        tts.base_lm.forward = make_recording_full_forward(
            "orig_base_forward", "enc_last", in_key="prefill_base_in", full_key="prefill_base_out"
        )
        tts.residual_lm.forward = make_recording_full_forward(
            "orig_res_forward", "res_last", in_key="prefill_res_in", full_key="prefill_res_out"
        )

        # 钩子 0/7：prefill 输入与超参（_inference 入口）+ fsq 全序列输出
        meta["orig_inference"] = tts._inference
        meta["orig_fsq"] = tts.fsq_layer.forward
        tts._inference = recording_inference
        tts.fsq_layer.forward = recording_fsq

        # 钩子 4：prefill 后快照截断 KV buffer（M4 串联真实种子）
        def wrap_fill(orig_fill, holder, out_key: str):
            def recording_fill_caches(kv_caches):
                orig_fill(kv_caches)
                t_prefill = kv_caches[0][0].size(2)
                lm_init[out_key] = _cpu(holder.kv_cache[:, :, :, :, :t_prefill, :])
                lm_init[f"{out_key}_t_prefill"] = int(t_prefill)
            return recording_fill_caches

        tts.base_lm.kv_cache.fill_caches = wrap_fill(
            tts.base_lm.kv_cache.fill_caches, tts.base_lm.kv_cache, "base_kv"
        )
        tts.residual_lm.kv_cache.fill_caches = wrap_fill(
            tts.residual_lm.kv_cache.fill_caches, tts.residual_lm.kv_cache, "res_kv"
        )

        # 钩子 5/6：AR 每步 ③④ 输入输出与 ⑤ 真实数据（M4 串联输入 / 开环校验）
        meta["orig_base_step"] = tts.base_lm.forward_step
        meta["orig_residual_step"] = tts.residual_lm.forward_step
        meta["orig_feat_encoder"] = tts.feat_encoder.forward
        meta["orig_enc_to_lm_proj"] = tts.enc_to_lm_proj.forward
        tts.base_lm.forward_step = recording_base_step
        tts.residual_lm.forward_step = recording_residual_step
        tts.feat_encoder.forward = recording_feat_encoder
        tts.enc_to_lm_proj.forward = recording_enc_to_lm_proj
        return model

    VoxCPM.from_pretrained = classmethod(patched_from_pretrained)

    # ---- 执行本仓 main.py（prompt 相对仓库根 assets/，输出 wav 相对本目录）--
    # 固定夹具随机性：在 runpy 之前注入全局 seed（main.py 不改动，保持与原仓零差异）
    random.seed(FIXTURE_SEED)
    np.random.seed(FIXTURE_SEED % (2 ** 32))
    torch.manual_seed(FIXTURE_SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(FIXTURE_SEED)
    print(f"夹具固定种子 FIXTURE_SEED={FIXTURE_SEED}（torch/{np}/random 全局 RNG）")
    print(f"执行 {LOCAL_MAIN}（录制 UnifiedCFM 输入 + VAE 解码窗口 + LM 状态）…")
    cwd = os.getcwd()
    os.chdir(LOCAL_ROOT)
    try:
        runpy.run_path(str(LOCAL_MAIN), run_name="__main__")
    finally:
        os.chdir(cwd)

    if not MAIN_OUTPUT_WAV.exists():
        raise FileNotFoundError(f"main.py 未产出 {MAIN_OUTPUT_WAV}，录制失败")
    shutil.copyfile(MAIN_OUTPUT_WAV, REFERENCE_WAV)
    reference_samples = sf.info(REFERENCE_WAV).frames

    # ---- LM 状态落盘 --------------------------------------------------------
    n_steps = len(lm_steps["input_embed"])
    if n_steps == 0 or "base_kv" not in lm_init or "enc_last" not in lm_init:
        raise RuntimeError("LM 状态录制失败：未捕获到 forward_step / prefill 数据")
    np.savez(LM_INIT_NPZ, **lm_init)
    np.savez(LM_STEPS_NPZ, **{k: np.stack(v) for k, v in lm_steps.items()})
    print(f"LM 状态: prefill T={lm_init['base_kv_t_prefill']}，AR 步数={n_steps} "
          f"→ {LM_INIT_NPZ.name} / {LM_STEPS_NPZ.name}")

    # ---- Prefill 状态落盘（阶段⑤'：输入 + 全序列 golden + 参考音色 latent）--
    for required in ("text_token", "text_mask", "feat", "feat_mask", "feat_embed",
                     "prefill_base_in", "prefill_base_out", "fsq_raw",
                     "prefill_res_in", "prefill_res_out"):
        if required not in prefill:
            raise RuntimeError(f"Prefill 录制失败：缺少 {required}")
    text_length = int(round(float(prefill["text_mask"].sum())))
    audio_length = int(round(float(prefill["feat_mask"].sum())))
    t_prefill = int(prefill["feat"].shape[0])
    prefill["text_length"] = text_length
    prefill["audio_length"] = audio_length
    prefill["t_prefill"] = t_prefill
    # 参考音色 latent 资产（denoise 后真实 prompt patch）：tts.py 文本→语音链路消费
    prefill["prompt_feat"] = prefill["feat"][text_length:]
    assert text_length + audio_length == t_prefill, (
        f"mask 长度不自洽：{text_length}+{audio_length} != {t_prefill}"
    )
    assert int(lm_init["base_kv_t_prefill"]) == t_prefill, (
        f"prefill T 不一致：feat {t_prefill} vs base_kv {int(lm_init['base_kv_t_prefill'])}"
    )
    np.savez(PREFILL_NPZ, **prefill)
    print(f"Prefill 状态: T={t_prefill}（text={text_length} / audio={audio_length}）"
          f"→ {PREFILL_NPZ.name}")

    manifest = {
        "torch_version": torch.__version__,
        "source": f"{LOCAL_MAIN} 字面执行（runpy，voxcpm 实现取自原仓）+ from_pretrained 录制钩子",
        "seed": FIXTURE_SEED,  # 夹具固定种子（runpy 前注入全局 RNG，main.py 不传 seed）
        "text": MAIN_TEXT,
        "prompt_text": MAIN_PROMPT_TEXT,
        "sample_rate": meta.get("sample_rate"),
        "hop_length": meta.get("chunk_size"),
        "patch_len_samples": 2 * meta.get("chunk_size", 640),
        "n_timesteps": len(frames[0]["t_span"]) - 1 if frames else None,
        "cfg_value": frames[0]["cfg_value"] if frames else None,
        "sway_sampling_coef": 1.0,
        "temperature": 1.0,
        "min_len": MIN_LEN,
        "num_frames": len(frames),
        "num_windows": len(windows),
        "reference_samples": reference_samples,
        "lm_init": LM_INIT_NPZ.name,
        "lm_steps": LM_STEPS_NPZ.name,
        "prefill": {
            "file": PREFILL_NPZ.name,
            "t_prefill": t_prefill,
            "text_length": text_length,
            "audio_length": audio_length,
            "min_len": int(prefill.get("arg_min_len", MIN_LEN)),
            "max_len": int(prefill["arg_max_len"]),
            "inference_timesteps": int(prefill["arg_inference_timesteps"]),
            "cfg_value": float(prefill["arg_cfg_value"]),
            "streaming_prefix_len": int(prefill.get("arg_streaming_prefix_len", 3)),
        },
        "frames": frames,
        "windows": windows,
    }
    write_manifest(manifest)

    sample_rate = manifest["sample_rate"]
    print(f"生成完成：{len(frames)} 帧 CFM 捕获 / {len(windows)} 个解码窗口")
    print(f"参考音频 → {REFERENCE_WAV}（{reference_samples} 采样 / {reference_samples / sample_rate:.2f} s）")
    print(f"manifest → {MANIFEST_PATH}")


if __name__ == "__main__":
    main()
