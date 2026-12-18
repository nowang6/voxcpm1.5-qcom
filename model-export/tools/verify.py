#!/usr/bin/env python
"""独立实现 vs 原仓库实现对拍（AudioVAE Decoder + UnifiedCFM/DiT + Base LM + Residual LM
+ Feature Encoder + Prompt Prefill 六腿）。

对拍输入为自造固定 seed 随机张量（阶段⑤' 及此前各 LM 腿为 mock randn），
不依赖 mock 数据：

- 腿 1 VAE decoder：本仓 AudioVAE（unified.safetensors）vs 原仓 audio_vae.py
  + audiovae.pth 全量权重，比较 decode 输出；
- 腿 2 DiT estimator：本仓 VoxCPMLocDiT（unified.safetensors）vs 原仓
  local_dit.py + pytorch_model.bin 的 feat_decoder.estimator.*，比较 CFG
  双分支口径的前向输出 v_pred；
- 腿 3 Base LM 单步：本仓 BaseLMStep（unified.safetensors）vs 原仓
  minicpm4/model.py forward_step + fsq_layer + stop 头，输入为 mock
  （randn input_embed + 不同 T_past 的 randn KV），比较 raw_hidden /
  fsq_hidden / stop_logits / KV cache 内容，并做 2 步链式解码验证；
- 腿 4 Residual LM 单步：本仓 ResidualLMStep（unified.safetensors）vs 原仓
  MiniCPMModel(6 层) forward_step + lm_to_dit_proj/res_to_dit_proj mu 拼接，
  输入为 mock（randn fsq_lm_hidden + randn input_embed + 不同 T_past 的
  randn KV），比较 residual_hidden / mu / KV cache 内容，并做 2 步链式验证；
- 腿 5 Feature Encoder：本仓 FeatureEncoderStep（unified.safetensors）vs
  原仓 locenc/local_encoder.py + enc_to_lm_proj，输入为 mock
  （randn pred_feat），比较 feat_encoder 输出与 curr_embed（AR 单步口径
  [B,1,2,64] 与 prompt 预填口径 [B,T,2,64] 两种形状）；
- 腿 6 Prompt Prefill：本仓 PromptPrefill（unified.safetensors，含
  embed_tokens）vs 原仓 voxcpm.py L794-854 的九步 prefill（base_lm +
  residual_lm 全序列因果 + fsq 回混 + fill_caches），输入为 mock
  （randn text_ids + randn prompt latent；含 T_a=0 无 prompt 口径），
  比较全部中间量与两套 KV cache，并做 prefill→单步缝合检查。

两侧同权重（官方 checkpoint 原始加载，bf16→fp32 无损）、同输入、CPU fp32
复算，预期 bit 级一致，阈值 PASS_THRESHOLD = 1e-6。

用法: python -m tools.verify
"""

from __future__ import annotations

import contextlib
import io
import json
import sys

import numpy as np
import torch
from dit import VoxCPMLocDiT
from feat import FeatureEncoderStep
from lm import BaseLMStep, ResidualLMStep
from vae import AudioVAE

from tools.common import (
    AUDIOVAE_PTH,
    MOCK_DIR,
    ORIG_CONFIG_JSON,
    PASS_THRESHOLD,
    PYTORCH_MODEL_BIN,
    UNIFIED_WEIGHTS_PATH,
    VOXCPM_REPO,
    WEIGHTS_DIR,
    _load_file_module,
    load_orig_audio_vae_module,
    load_orig_locdit_module,
    load_orig_locenc_module,
)

# 原仓 FSQ 量化层文件（仅依赖 torch，按路径加载绕过 voxcpm 包重依赖链）
ORIG_SQ_PY = VOXCPM_REPO / "voxcpm" / "modules" / "layers" / "scalar_quantization_layer.py"


def verify_vae_decoder(device: str = "cpu") -> float:
    """腿 1：VAE decoder 对拍，返回 max|Δ|。"""
    if not UNIFIED_WEIGHTS_PATH.exists():
        raise FileNotFoundError(f"缺少 {UNIFIED_WEIGHTS_PATH}，请先运行 `python -m tools.export_weights`")

    print(f"[VAE] 加载独立 AudioVAE decoder（device={device}）…")
    mine = AudioVAE.from_weights(WEIGHTS_DIR, device=device)

    print(f"[VAE] 加载原仓库 AudioVAE + {AUDIOVAE_PTH.name} …")
    orig_mod = load_orig_audio_vae_module()
    orig = orig_mod.AudioVAE()
    payload = torch.load(AUDIOVAE_PTH, map_location="cpu", weights_only=True)
    orig.load_state_dict(payload["state_dict"], strict=True)
    orig.eval()

    max_diff = 0.0
    for seed, t_frames in ((0, 6), (1, 14)):  # 6 帧 = 流式窗口口径；14 帧 = 长窗
        gen = torch.Generator().manual_seed(seed)
        z = torch.randn(1, 64, t_frames, generator=gen).to(device)
        y_mine = mine.decode(z)
        with torch.no_grad():  # 原仓 decode 无 no_grad 包装
            y_ref = orig.decode(z)
        diff = float((y_mine - y_ref).abs().max().detach())
        max_diff = max(max_diff, diff)
        print(f"[VAE] z [1,64,{t_frames}] → y {tuple(y_mine.shape)}: max|Δ| = {diff:.3e}")
    return max_diff


def build_orig_estimator() -> torch.nn.Module:
    """原仓库 VoxCPMLocDiT：decoder_config = lm_config 深拷贝 + dit_config 覆写（voxcpm.py L165-175）。

    load_state_dict 会把 bf16 权重 copy_ 进 fp32 参数（无损），与本仓导出权重逐位一致。
    """
    orig = load_orig_locdit_module()

    cfg_json = json.loads(ORIG_CONFIG_JSON.read_text(encoding="utf-8"))
    decoder_config = orig.MiniCPM4Config(**cfg_json["lm_config"])
    dit_cfg = cfg_json["dit_config"]
    decoder_config.hidden_size = dit_cfg["hidden_dim"]
    decoder_config.intermediate_size = dit_cfg["ffn_dim"]
    decoder_config.num_attention_heads = dit_cfg["num_heads"]
    decoder_config.num_hidden_layers = dit_cfg["num_layers"]
    decoder_config.kv_channels = dit_cfg.get("kv_channels")
    decoder_config.vocab_size = 0

    estimator = orig.VoxCPMLocDiT(decoder_config, in_channels=cfg_json["feat_dim"])

    full_sd = torch.load(PYTORCH_MODEL_BIN, map_location="cpu", weights_only=True)["state_dict"]
    prefix = "feat_decoder.estimator."
    sd = {k.removeprefix(prefix): v for k, v in full_sd.items() if k.startswith(prefix)}
    estimator.load_state_dict(sd, strict=True)
    estimator.eval()
    return estimator


def verify_dit(device: str = "cpu") -> float:
    """腿 2：DiT estimator 对拍（CFG 双分支 2B 口径），返回 max|Δ|。"""
    print(f"[DiT] 加载独立 VoxCPMLocDiT（device={device}）…")
    mine = VoxCPMLocDiT.from_weights(WEIGHTS_DIR, device=device)

    print(f"[DiT] 加载原仓库 VoxCPMLocDiT（{VOXCPM_REPO.name} + {PYTORCH_MODEL_BIN.name}）…")
    orig = build_orig_estimator()

    max_diff = 0.0
    for seed, t_value in ((0, 1.0), (1, 0.55), (2, 0.1)):  # 覆盖 t 从 1 到 0 的采样区间
        gen = torch.Generator().manual_seed(seed)
        x_in = torch.randn(2, 64, 2, generator=gen)
        mu_in = torch.randn(2, 1024, generator=gen)
        mu_in[1].zero_()  # CFG 无条件分支：mu 置零
        cond_in = torch.randn(2, 64, 2, generator=gen)
        t_in = torch.full((2,), t_value)
        dt_in = torch.zeros(2)  # 非 mean_mode 下 dt 恒 0
        inputs = (x_in.to(device), mu_in.to(device), t_in.to(device), cond_in.to(device), dt_in.to(device))

        v_mine = mine(*inputs)
        # 原实现 RMSNorm 有 debug print 且无 no_grad，前向期间抑制 stdout 并关梯度
        with contextlib.redirect_stdout(io.StringIO()), torch.no_grad():
            v_ref = orig(*inputs)

        diff = float((v_mine - v_ref).abs().max())
        max_diff = max(max_diff, diff)
        print(f"[DiT] t = {t_value:.2f}: v_pred {tuple(v_mine.shape)}, max|Δ| = {diff:.3e}")
    return max_diff


def build_orig_base_lm_parts(device: str = "cpu", with_embed: bool = False):
    """原仓库 Base LM 单步解码三件套：MiniCPMModel + fsq_layer + stop 头。

    - MiniCPMModel 用 lm_config 原样构造（对照 build_orig_estimator 的范式，
      但不做 dit_config 覆写）；with_embed=False（默认）时 vocab_size 置 0 →
      embed_tokens=Identity，跳过 75M 参数的 embed_tokens 加载（单步前向不
      参与，数值无影响）；with_embed=True（腿 6 Prefill）时加载 embed_tokens；
    - fsq_layer 直接加载原仓 scalar_quantization_layer.py 的类；
    - stop_proj/stop_head 是裸 Linear，直接构造加载。

    load_state_dict 会把 bf16 权重 copy_ 进 fp32 参数（无损），与本仓导出
    权重逐位一致。
    """
    load_orig_locdit_module()  # 确保 origx.minicpm4 已载入 sys.modules
    import origx.minicpm4 as orig_minicpm4

    cfg_json = json.loads(ORIG_CONFIG_JSON.read_text(encoding="utf-8"))
    lm_cfg = orig_minicpm4.MiniCPM4Config(**cfg_json["lm_config"])
    if not with_embed:
        lm_cfg.vocab_size = 0  # 不建 embed_tokens（单步对拍不参与）

    orig_lm = orig_minicpm4.MiniCPMModel(lm_cfg)

    full_sd = torch.load(PYTORCH_MODEL_BIN, map_location="cpu", weights_only=True)["state_dict"]
    lm_sd = {
        k.removeprefix("base_lm."): v
        for k, v in full_sd.items()
        if k.startswith("base_lm.")
        and (with_embed or not k.startswith("base_lm.embed_tokens."))
    }
    orig_lm.load_state_dict(lm_sd, strict=True)
    orig_lm.eval()

    # fsq_layer：原仓类，权重 fsq_layer.* strip 前缀
    sq_mod = _load_file_module("origx.scalar_quantization_layer", ORIG_SQ_PY)
    orig_fsq = sq_mod.ScalarQuantizationLayer(
        cfg_json["lm_config"]["hidden_size"],
        cfg_json["lm_config"]["hidden_size"],
        latent_dim=cfg_json["scalar_quantization_latent_dim"],
        scale=cfg_json["scalar_quantization_scale"],
    )
    fsq_sd = {k.removeprefix("fsq_layer."): v for k, v in full_sd.items() if k.startswith("fsq_layer.")}
    orig_fsq.load_state_dict(fsq_sd, strict=True)
    orig_fsq.eval()

    # stop_proj（带 bias）/ stop_head（无 bias）：裸 Linear
    orig_stop_proj = torch.nn.Linear(cfg_json["lm_config"]["hidden_size"], cfg_json["lm_config"]["hidden_size"])
    stop_proj_sd = {k.removeprefix("stop_proj."): v for k, v in full_sd.items() if k.startswith("stop_proj.")}
    orig_stop_proj.load_state_dict(stop_proj_sd, strict=True)
    orig_stop_proj.eval()

    orig_stop_head = torch.nn.Linear(cfg_json["lm_config"]["hidden_size"], 2, bias=False)
    # load_state_dict 走 copy_ 会自动转 fp32，直接赋值 data 需手动上转（bf16→fp32 无损）
    orig_stop_head.weight.data = full_sd["stop_head.weight"].to(torch.float32)
    orig_stop_head.eval()

    return orig_lm, orig_fsq, orig_stop_proj, orig_stop_head, cfg_json["max_length"]


def _fill_mock_kv(cache, t_past: int, seed: int, num_layers: int, nkv: int, head_dim: int) -> None:
    """把同一套 mock past_kv（randn）灌入给定 cache（两侧属性名一致：kv_cache）。"""
    gen = torch.Generator().manual_seed(seed)
    for i in range(num_layers):
        k = torch.randn(1, nkv, t_past, head_dim, generator=gen)
        v = torch.randn(1, nkv, t_past, head_dim, generator=gen)
        cache.kv_cache[0, i][:, :, :t_past, :] = k
        cache.kv_cache[1, i][:, :, :t_past, :] = v
    cache.current_length = t_past


def verify_base_lm(device: str = "cpu") -> float:
    """腿 3：Base LM 单步解码对拍（mock 输入：randn embed + randn past_kv）。"""
    print(f"[LM] 加载独立 BaseLMStep（device={device}）…")
    mine = BaseLMStep.from_weights(WEIGHTS_DIR, device=device)
    mine.setup_cache(batch_size=1, device=device)

    print(f"[LM] 加载原仓库 MiniCPMModel + fsq_layer + stop 头（{VOXCPM_REPO.name} + {PYTORCH_MODEL_BIN.name}）…")
    orig_lm, orig_fsq, orig_stop_proj, orig_stop_head, max_length = build_orig_base_lm_parts(device=device)
    orig_lm.setup_cache(1, max_length, torch.device(device), torch.float32)

    max_diff = 0.0
    for t_past in (0, 10, 50, 100):  # 覆盖 KV cache 从空到增长
        for step_i in range(2):  # 链式 2 步：验证 cache 递增写入
            gen = torch.Generator().manual_seed(t_past * 100 + step_i)
            input_embed = torch.randn(1, 1024, generator=gen).to(device)
            position = t_past + step_i
            position_id = torch.tensor([position]).to(device)

            if step_i == 0:
                mine.base_lm.kv_cache.kv_cache.zero_()
                orig_lm.kv_cache.kv_cache.zero_()
                _fill_mock_kv(
                    mine.base_lm.kv_cache, t_past, seed=t_past, num_layers=24, nkv=2, head_dim=64
                )
                _fill_mock_kv(
                    orig_lm.kv_cache, t_past, seed=t_past, num_layers=24, nkv=2, head_dim=64
                )

            out_mine = mine.forward_step(input_embed, position_id)
            # 原实现 RMSNorm 有 debug print 且无 no_grad，前向期间抑制 stdout 并关梯度
            with contextlib.redirect_stdout(io.StringIO()), torch.no_grad():
                raw_ref = orig_lm.forward_step(input_embed, position_id)
                fsq_ref = orig_fsq(raw_ref)
                stop_ref = orig_stop_head(torch.nn.functional.silu(orig_stop_proj(fsq_ref)))

            pairs = [
                ("raw_hidden", out_mine["raw_hidden"], raw_ref),
                ("fsq_hidden", out_mine["fsq_hidden"], fsq_ref),
                ("stop_logits", out_mine["stop_logits"], stop_ref),
                ("kv_cache", mine.base_lm.kv_cache.kv_cache, orig_lm.kv_cache.kv_cache),
            ]
            diff = max(float((a - b).abs().max()) for _, a, b in pairs)
            max_diff = max(max_diff, diff)
            print(
                f"[LM] T_past={t_past:>3} step{step_i}: "
                f"raw|Δ|={float((out_mine['raw_hidden'] - raw_ref).abs().max()):.3e} "
                f"fsq|Δ|={float((out_mine['fsq_hidden'] - fsq_ref).abs().max()):.3e} "
                f"stop|Δ|={float((out_mine['stop_logits'] - stop_ref).abs().max()):.3e} "
                f"kv|Δ|={float((mine.base_lm.kv_cache.kv_cache - orig_lm.kv_cache.kv_cache).abs().max()):.3e}"
            )
    return max_diff


def build_orig_residual_lm_parts(device: str = "cpu"):
    """原仓库 Residual LM 单步解码：MiniCPMModel(6 层) + mu 拼接两个 proj。

    对齐 voxcpm.py L147-152：lm_config 深拷贝仅改 num_hidden_layers=
    config.residual_lm_num_layers、vocab_size=0（→ embed_tokens=Identity，
    checkpoint 中亦无该权重）；其余结构与 base_lm 完全一致。
    """
    load_orig_locdit_module()  # 确保 origx.minicpm4 已载入 sys.modules
    import origx.minicpm4 as orig_minicpm4

    cfg_json = json.loads(ORIG_CONFIG_JSON.read_text(encoding="utf-8"))
    res_cfg = orig_minicpm4.MiniCPM4Config(**cfg_json["lm_config"])
    res_cfg.num_hidden_layers = cfg_json["residual_lm_num_layers"]
    res_cfg.vocab_size = 0  # → embed_tokens=Identity

    orig_res = orig_minicpm4.MiniCPMModel(res_cfg)

    full_sd = torch.load(PYTORCH_MODEL_BIN, map_location="cpu", weights_only=True)["state_dict"]
    res_sd = {
        k.removeprefix("residual_lm."): v
        for k, v in full_sd.items()
        if k.startswith("residual_lm.")
    }
    orig_res.load_state_dict(res_sd, strict=True)
    orig_res.eval()

    hidden = cfg_json["lm_config"]["hidden_size"]
    # lm_to_dit_proj / res_to_dit_proj：裸 Linear(1024→1024)，带 bias
    orig_lm_proj = torch.nn.Linear(hidden, hidden)
    orig_lm_proj.load_state_dict(
        {k.removeprefix("lm_to_dit_proj."): v for k, v in full_sd.items() if k.startswith("lm_to_dit_proj.")}
    )
    orig_lm_proj.eval()

    orig_res_proj = torch.nn.Linear(hidden, hidden)
    orig_res_proj.load_state_dict(
        {k.removeprefix("res_to_dit_proj."): v for k, v in full_sd.items() if k.startswith("res_to_dit_proj.")}
    )
    orig_res_proj.eval()

    return orig_res, orig_lm_proj, orig_res_proj, cfg_json["max_length"]


def verify_residual_lm(device: str = "cpu") -> float:
    """腿 4：Residual LM 单步解码对拍（mock 输入：randn fsq_lm_hidden + randn input_embed + randn past_kv）。"""
    print(f"[RES] 加载独立 ResidualLMStep（device={device}）…")
    mine = ResidualLMStep.from_weights(WEIGHTS_DIR, device=device)
    mine.setup_cache(batch_size=1, device=device)

    print(f"[RES] 加载原仓库 MiniCPMModel(6 层) + dit_proj（{VOXCPM_REPO.name} + {PYTORCH_MODEL_BIN.name}）…")
    orig_res, orig_lm_proj, orig_res_proj, max_length = build_orig_residual_lm_parts(device=device)
    orig_res.setup_cache(1, max_length, torch.device(device), torch.float32)

    num_layers = mine.config.residual_num_hidden_layers
    max_diff = 0.0
    for t_past in (0, 10, 50, 100):  # 覆盖 KV cache 从空到增长
        for step_i in range(2):  # 链式 2 步：验证 cache 递增写入
            gen = torch.Generator().manual_seed(t_past * 100 + step_i)
            fsq_lm_hidden = torch.randn(1, 1024, generator=gen).to(device)
            input_embed = torch.randn(1, 1024, generator=gen).to(device)
            position = t_past + step_i
            position_id = torch.tensor([position]).to(device)

            if step_i == 0:
                mine.residual_lm.kv_cache.kv_cache.zero_()
                orig_res.kv_cache.kv_cache.zero_()
                _fill_mock_kv(
                    mine.residual_lm.kv_cache, t_past, seed=t_past, num_layers=num_layers, nkv=2, head_dim=64
                )
                _fill_mock_kv(
                    orig_res.kv_cache, t_past, seed=t_past, num_layers=num_layers, nkv=2, head_dim=64
                )

            out_mine = mine.forward_step(fsq_lm_hidden, input_embed, position_id)
            # 原实现 RMSNorm 有 debug print 且无 no_grad，前向期间抑制 stdout 并关梯度
            with contextlib.redirect_stdout(io.StringIO()), torch.no_grad():
                res_ref = orig_res.forward_step(fsq_lm_hidden + input_embed, position_id)
                mu_ref = orig_lm_proj(fsq_lm_hidden) + orig_res_proj(res_ref)

            pairs = [
                ("residual_hidden", out_mine["residual_hidden"], res_ref),
                ("mu", out_mine["mu"], mu_ref),
                ("kv_cache", mine.residual_lm.kv_cache.kv_cache, orig_res.kv_cache.kv_cache),
            ]
            diff = max(float((a - b).abs().max()) for _, a, b in pairs)
            max_diff = max(max_diff, diff)
            print(
                f"[RES] T_past={t_past:>3} step{step_i}: "
                f"res|Δ|={float((out_mine['residual_hidden'] - res_ref).abs().max()):.3e} "
                f"mu|Δ|={float((out_mine['mu'] - mu_ref).abs().max()):.3e} "
                f"kv|Δ|={float((mine.residual_lm.kv_cache.kv_cache - orig_res.kv_cache.kv_cache).abs().max()):.3e}"
            )
    return max_diff


def build_orig_feat_encoder(device: str = "cpu"):
    """原仓库 Feature Encoder：VoxCPMLocEnc + enc_to_lm_proj。

    对齐 voxcpm.py L156-162：encoder_config = lm_config 深拷贝后覆写
    hidden_size/intermediate_size/num_attention_heads/num_hidden_layers=4、
    vocab_size=0（→ embed_tokens=Identity），其余（GQA/RoPE/rms_norm_eps）
    继承 lm_config；input_dim = config.json feat_dim(64)。
    """
    orig = load_orig_locenc_module()
    import origx.minicpm4 as orig_minicpm4

    cfg_json = json.loads(ORIG_CONFIG_JSON.read_text(encoding="utf-8"))
    enc_cfg = orig_minicpm4.MiniCPM4Config(**cfg_json["lm_config"])
    encoder_config = cfg_json["encoder_config"]
    enc_cfg.hidden_size = encoder_config["hidden_dim"]
    enc_cfg.intermediate_size = encoder_config["ffn_dim"]
    enc_cfg.num_attention_heads = encoder_config["num_heads"]
    enc_cfg.num_hidden_layers = encoder_config["num_layers"]
    enc_cfg.vocab_size = 0  # → embed_tokens=Identity

    orig_enc = orig.VoxCPMLocEnc(enc_cfg, input_dim=cfg_json["feat_dim"])

    full_sd = torch.load(PYTORCH_MODEL_BIN, map_location="cpu", weights_only=True)["state_dict"]
    enc_sd = {
        k.removeprefix("feat_encoder."): v
        for k, v in full_sd.items()
        if k.startswith("feat_encoder.")
    }
    orig_enc.load_state_dict(enc_sd, strict=True)
    orig_enc.eval()

    hidden = cfg_json["encoder_config"]["hidden_dim"]
    orig_proj = torch.nn.Linear(hidden, cfg_json["lm_config"]["hidden_size"])
    orig_proj.load_state_dict(
        {k.removeprefix("enc_to_lm_proj."): v for k, v in full_sd.items() if k.startswith("enc_to_lm_proj.")}
    )
    orig_proj.eval()
    return orig_enc, orig_proj


def verify_feat_encoder(device: str = "cpu") -> float:
    """腿 5：Feature Encoder 对拍（mock 输入：randn pred_feat）。

    两种口径：AR 单步 [1,1,2,64] 与 prompt 预填 [1,7,2,64]；比较
    feat_encoder 输出 [B,T,1024] 与 enc_to_lm_proj 后的 curr_embed。
    """
    print(f"[ENC] 加载独立 FeatureEncoderStep（device={device}）…")
    mine = FeatureEncoderStep.from_weights(WEIGHTS_DIR, device=device)

    print(f"[ENC] 加载原仓库 VoxCPMLocEnc + enc_to_lm_proj（{VOXCPM_REPO.name} + {PYTORCH_MODEL_BIN.name}）…")
    orig_enc, orig_proj = build_orig_feat_encoder(device=device)

    max_diff = 0.0
    for seed, t_patches in ((0, 1), (1, 7)):  # T=1：AR 单步；T=7：prompt 预填
        gen = torch.Generator().manual_seed(seed)
        pred_feat = torch.randn(1, t_patches, 2, 64, generator=gen).to(device)

        feat_mine = mine.feat_encoder(pred_feat)
        curr_mine = mine.enc_to_lm_proj(feat_mine)
        # 原实现 RMSNorm 有 debug print 且无 no_grad，前向期间抑制 stdout 并关梯度
        with contextlib.redirect_stdout(io.StringIO()), torch.no_grad():
            feat_ref = orig_enc(pred_feat)
            curr_ref = orig_proj(feat_ref)

        pairs = [
            ("feat_out", feat_mine, feat_ref),
            ("curr_embed", curr_mine, curr_ref),
        ]
        diff = max(float((a - b).abs().max()) for _, a, b in pairs)
        max_diff = max(max_diff, diff)
        print(
            f"[ENC] T={t_patches}: feat {tuple(feat_mine.shape)}, "
            f"feat|Δ|={float((feat_mine - feat_ref).abs().max()):.3e} "
            f"curr|Δ|={float((curr_mine - curr_ref).abs().max()):.3e}"
        )
    return max_diff


def verify_prefill(device: str = "cpu") -> float:
    """腿 6：Prompt Prefill 对拍（mock 输入：randn text_ids + randn prompt latent）。

    逐行复刻 voxcpm.py L794-854 的 prefill 九步（feat_embed → embed×scale_emb
    → mask 回混 → base_lm 全序列因果 → fill_caches → fsq 全位置回混 → 末位
    hidden → residual_inputs → residual_lm 全序列 → fill_caches），比较全部
    中间量、两套 KV cache，并做 prefill→单步缝合检查（风险最高接缝）。

    另含腿 6b（信息级，不进门限）：assets/mock/prefill.npz 存在时，用原仓
    真实推理录制的 prefill 输入重放本仓实现，打印 vs bf16/CUDA 录制值的
    max|Δ| 与 cos（跨精度漂移量级参考）。
    """
    from lm import PromptPrefill, build_prefill_inputs

    print(f"[PRE] 加载独立 PromptPrefill（device={device}）…")
    mine = PromptPrefill.from_weights(WEIGHTS_DIR, device=device)
    mine.setup_caches(batch_size=1, device=device)

    print(f"[PRE] 加载原仓库 prefill 全套（{VOXCPM_REPO.name} + {PYTORCH_MODEL_BIN.name}）…")
    orig_base, orig_fsq, orig_stop_proj, orig_stop_head, _ = build_orig_base_lm_parts(
        device=device, with_embed=True
    )
    orig_res, orig_lm_proj, orig_res_proj, max_length = build_orig_residual_lm_parts(device=device)
    orig_enc, orig_enc_proj = build_orig_feat_encoder(device=device)
    orig_base.setup_cache(1, max_length, torch.device(device), torch.float32)
    orig_res.setup_cache(1, max_length, torch.device(device), torch.float32)

    def orig_prefill(text_token, text_mask, feat, feat_mask):
        """原仓 prefill 九步（对照 voxcpm.py L794-854 逐行）。"""
        feat_embed = orig_enc(feat)
        feat_embed = orig_enc_proj(feat_embed)
        scale_emb = 1.0  # use_mup=False（voxcpm.py L801-804）
        text_embed = orig_base.embed_tokens(text_token) * scale_emb
        combined_embed = text_mask.unsqueeze(-1) * text_embed + feat_mask.unsqueeze(-1) * feat_embed

        prefix_feat_cond = feat[:, -1, ...]
        enc_raw, kv_tuple = orig_base(inputs_embeds=combined_embed, is_causal=True)
        orig_base.kv_cache.fill_caches(kv_tuple)

        feat_mask_3d = feat_mask.unsqueeze(-1)
        text_mask_3d = text_mask.unsqueeze(-1)
        fsq_outputs = orig_fsq(enc_raw)
        enc_outputs = fsq_outputs * feat_mask_3d + enc_raw * text_mask_3d
        lm_hidden = enc_outputs[:, -1, :]

        residual_inputs = enc_outputs + feat_mask_3d * feat_embed
        residual_outputs, residual_kv_tuple = orig_res(inputs_embeds=residual_inputs, is_causal=True)
        orig_res.kv_cache.fill_caches(residual_kv_tuple)
        residual_hidden = residual_outputs[:, -1, :]
        return{
            "feat_embed": feat_embed,
            "combined_embed": combined_embed,
            "enc_outputs_raw": enc_raw,
            "enc_outputs": enc_outputs,
            "lm_hidden": lm_hidden,
            "residual_inputs": residual_inputs,
            "residual_outputs": residual_outputs,
            "residual_hidden": residual_hidden,
            "prefix_feat_cond": prefix_feat_cond,
        }

    max_diff = 0.0
    for case, (seed, n_text, n_audio) in enumerate(((0, 17, 7), (1, 6, 0))):
        # case 0：文本 + prompt latent（文本位 feat 清零，对齐真实拼接语义）
        # case 1：无 prompt（T_a=0，覆盖 context_patches=None 守卫与全文本 mask）
        gen = torch.Generator().manual_seed(seed)
        text_ids = torch.randint(0, 73448, (n_text,), generator=gen)
        if n_audio > 0:
            feat_all = torch.randn(1, n_text + 1 + n_audio, 2, 64, generator=gen)
            feat_all[:, : n_text + 1] = 0
            prompt_feat = feat_all[0, n_text + 1 :]
        else:
            prompt_feat = torch.zeros(0, 2, 64)
        inputs = build_prefill_inputs(text_ids.tolist(), prompt_feat, device=device)
        kw = {k: inputs[k] for k in ("text_token", "text_mask", "feat", "feat_mask")}

        r_mine = mine.forward(**kw)
        # 原实现 RMSNorm 有 debug print 且无 no_grad，前向期间抑制 stdout 并关梯度
        with contextlib.redirect_stdout(io.StringIO()), torch.no_grad():
            r_ref = orig_prefill(**kw)

        t = inputs["t_prefill"]
        assert mine.t_prefill == t and mine.base.base_lm.kv_cache.current_length == t
        assert mine.residual.residual_lm.kv_cache.current_length == t
        assert (r_mine.context_patches is None) if n_audio == 0 else (r_mine.context_patches is not None)

        pairs = [
            ("feat_embed", r_mine.feat_embed, r_ref["feat_embed"]),
            ("combined_embed", r_mine.combined_embed, r_ref["combined_embed"]),
            ("enc_outputs_raw", r_mine.enc_outputs_raw, r_ref["enc_outputs_raw"]),
            ("enc_outputs", r_mine.enc_outputs, r_ref["enc_outputs"]),
            ("lm_hidden", r_mine.lm_hidden, r_ref["lm_hidden"]),
            ("residual_inputs", r_mine.residual_inputs, r_ref["residual_inputs"]),
            ("residual_outputs", r_mine.residual_outputs, r_ref["residual_outputs"]),
            ("residual_hidden", r_mine.residual_hidden, r_ref["residual_hidden"]),
            ("prefix_feat_cond", r_mine.prefix_feat_cond, r_ref["prefix_feat_cond"]),
            ("base_kv", mine.base.base_lm.kv_cache.kv_cache, orig_base.kv_cache.kv_cache),
            ("res_kv", mine.residual.residual_lm.kv_cache.kv_cache, orig_res.kv_cache.kv_cache),
        ]
        diff = max(float((a - b).abs().max()) for _, a, b in pairs)
        max_diff = max(max_diff, diff)
        detail = " ".join(f"{n}|Δ|={float((a - b).abs().max()):.1e}" for n, a, b in pairs)
        print(f"[PRE] case{case}（text={n_text}+1 audio={n_audio} T={t}）: {detail}")

        # --- prefill→单步缝合检查：同一 curr_embed 续跑 1 步，比较全部输出 ---
        gen2 = torch.Generator().manual_seed(seed + 100)
        curr_embed = torch.randn(1, 1024, generator=gen2).to(device)
        pos_mine = mine.base.base_lm.kv_cache.step()
        pos_ref = orig_base.kv_cache.step()
        assert pos_mine == pos_ref == t, f"接缝位置不一致 {pos_mine}/{pos_ref}/{t}"
        out3_mine = mine.base.forward_step(curr_embed, torch.tensor([pos_mine]))
        mine_res_out = mine.residual.forward_step(
            out3_mine["fsq_hidden"], curr_embed, torch.tensor([mine.residual.residual_lm.kv_cache.step()])
        )
        with contextlib.redirect_stdout(io.StringIO()), torch.no_grad():
            raw_ref = orig_base.forward_step(curr_embed, torch.tensor([pos_ref]))
            fsq_ref = orig_fsq(raw_ref)
            stop_ref = orig_stop_head(torch.nn.functional.silu(orig_stop_proj(fsq_ref)))
            pos_ref_r = orig_res.kv_cache.step()
            res_ref = orig_res.forward_step(fsq_ref + curr_embed, torch.tensor([pos_ref_r]))
            mu_ref = orig_lm_proj(fsq_ref) + orig_res_proj(res_ref)

        seam_pairs = [
            ("raw_hidden", out3_mine["raw_hidden"], raw_ref),
            ("fsq_hidden", out3_mine["fsq_hidden"], fsq_ref),
            ("stop_logits", out3_mine["stop_logits"], stop_ref),
            ("residual_hidden", mine_res_out["residual_hidden"], res_ref),
            ("mu", mine_res_out["mu"], mu_ref),
            ("base_kv", mine.base.base_lm.kv_cache.kv_cache, orig_base.kv_cache.kv_cache),
            ("res_kv", mine.residual.residual_lm.kv_cache.kv_cache, orig_res.kv_cache.kv_cache),
        ]
        seam_diff = max(float((a - b).abs().max()) for _, a, b in seam_pairs)
        max_diff = max(max_diff, seam_diff)
        detail = " ".join(f"{n}|Δ|={float((a - b).abs().max()):.1e}" for n, a, b in seam_pairs)
        print(f"[PRE] case{case} 缝合单步: {detail}")

    # --- 腿 6b：真实录制输入重放（信息级，不进门限） ---
    prefill_npz = MOCK_DIR / "prefill.npz"
    if prefill_npz.exists():
        data = np.load(prefill_npz)
        kw = {
            "text_token": torch.from_numpy(data["text_token"]).long().unsqueeze(0),
            "text_mask": torch.from_numpy(data["text_mask"]).float().unsqueeze(0),
            "feat": torch.from_numpy(data["feat"]).float().unsqueeze(0),
            "feat_mask": torch.from_numpy(data["feat_mask"]).float().unsqueeze(0),
        }
        r = mine.forward(**kw)
        fsq_raw = torch.from_numpy(data["fsq_raw"]).float().unsqueeze(0)
        # 回混结果未直接录制：由 fsq_raw·feat_mask + base_out·text_mask 确定性重建
        enc_rebuilt = (
            fsq_raw * kw["feat_mask"].unsqueeze(-1)
            + torch.from_numpy(data["prefill_base_out"]).float().unsqueeze(0) * kw["text_mask"].unsqueeze(-1)
        )
        print("[PRE-6b] 真实录制输入重放（vs 原仓 bf16/CUDA 录制，跨精度漂移仅报告）：")
        for name, mine_v, ref in (
            ("feat_embed", r.feat_embed, torch.from_numpy(data["feat_embed"]).float().unsqueeze(0)),
            ("enc_outputs_raw", r.enc_outputs_raw, torch.from_numpy(data["prefill_base_out"]).float().unsqueeze(0)),
            ("enc_outputs", r.enc_outputs, enc_rebuilt),
            ("residual_outputs", r.residual_outputs, torch.from_numpy(data["prefill_res_out"]).float().unsqueeze(0)),
        ):
            d = float((mine_v - ref).abs().max())
            cos = torch.nn.functional.cosine_similarity(mine_v.flatten(), ref.flatten(), dim=0)
            print(f"[PRE-6b]   {name}: max|Δ|={d:.3e} cos={cos:.6f}")
    else:
        print("[PRE-6b] assets/mock/prefill.npz 不存在，跳过真实数据重放（先运行 record_mock）")

    return max_diff


def main() -> None:
    device = "cpu"
    vae_diff = verify_vae_decoder(device=device)
    dit_diff = verify_dit(device=device)
    lm_diff = verify_base_lm(device=device)
    res_diff = verify_residual_lm(device=device)
    enc_diff = verify_feat_encoder(device=device)
    prefill_diff = verify_prefill(device=device)

    max_all = max(vae_diff, dit_diff, lm_diff, res_diff, enc_diff, prefill_diff)
    status = "PASS" if max_all <= PASS_THRESHOLD else "FAIL"
    print(
        f"对拍结果: {status}（VAE max|Δ| = {vae_diff:.3e}, DiT max|Δ| = {dit_diff:.3e}, "
        f"LM max|Δ| = {lm_diff:.3e}, ResidualLM max|Δ| = {res_diff:.3e}, "
        f"FeatEnc max|Δ| = {enc_diff:.3e}, Prefill max|Δ| = {prefill_diff:.3e}，"
        f"阈值 {PASS_THRESHOLD:g}）"
    )

    if status == "FAIL":
        sys.exit(1)


if __name__ == "__main__":
    main()
