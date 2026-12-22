"""默认导出 CFG 蒸馏版统一权重，使用 --official 导出官方版。

从官方 checkpoint 导出统一权重（AudioVAE Decoder + UnifiedCFM/DiT + Base LM + Residual LM
+ Feature Encoder + Prompt Prefill 一个整体）：

/data/models/VoxCPM1.5/audiovae.pth      decoder.*                → audio_vae.decoder.*
/data/models/VoxCPM1.5/model.safetensors feat_decoder.estimator.* → dit.*
                                         base_lm.*（含 embed_tokens）→ base_lm.*
                                         fsq_layer.*              → fsq_layer.*
                                         stop_proj.*/stop_head.*  → 原样
                                         residual_lm.*            → 原样
                                         lm_to_dit_proj.*/res_to_dit_proj.* → 原样
                                         feat_encoder.*           → 原样
                                         enc_to_lm_proj.*         → 原样
    → assets/weights/official/unified.safetensors（617 张量，fp32）

CFG 蒸馏（默认）：dit.* 改由蒸馏 safetensors（estimator 裸键名，
91 张量 = 87 同名覆盖 + cfg_mlp 4 键）整体提供，其余 8 组仍取官方 checkpoint
（LM 栈/VAE 冻结未变）→ assets/weights/cfg/k12_single_v1/unified.safetensors（621 张量，fp32）。

fp32 不降精度（DiT 侧 bf16→fp32 无损上转）；VAE weight_norm 旧式
weight_g/weight_v 键名原样保留（load_state_dict 直接兼容，GGUF 导出时才合并）。
VAE encoder 不在统一导出范围；base_lm.embed_tokens（[73448,1024]，
Prefill 文本嵌入）随统一权重导出；residual_lm 为 lm_config 深拷贝仅改 8 层
（无 embed_tokens 键，原样保留）。

用法: python -m tools.export_weights [--official | --dit-weights [PATH]] [--output PATH]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from safetensors.torch import save_file

from .common import (
    AUDIOVAE_PTH,
    DISTILL_DIT_SAFETENSORS,
    DISTILL_DIT_TOTAL,
    UNIFIED_DISTILL_WEIGHTS_PATH,
    UNIFIED_WEIGHTS_PATH,
    OutputConflict,
    guard_output,
    load_distill_state_dict,
    load_orig_state_dict,
)

VAE_SRC_PREFIX, VAE_DST_PREFIX = "decoder.", "audio_vae.decoder."
DIT_SRC_PREFIX, DIT_DST_PREFIX = "feat_decoder.estimator.", "dit."
LM_SRC_PREFIX, LM_DST_PREFIX = "base_lm.", "base_lm."
FSQ_SRC_PREFIX, FSQ_DST_PREFIX = "fsq_layer.", "fsq_layer."
STOP_PREFIXES = ("stop_proj.", "stop_head.")  # 原样保留前缀
RESIDUAL_SRC_PREFIX, RESIDUAL_DST_PREFIX = "residual_lm.", "residual_lm."
DIT_PROJ_PREFIXES = ("lm_to_dit_proj.", "res_to_dit_proj.")  # 原样保留前缀
FEAT_PREFIXES = ("feat_encoder.", "enc_to_lm_proj.")  # 原样保留前缀

EXPECTED_TOTAL = 617  # 150(audio_vae.decoder) + 87(dit) + 225(base_lm 218 含 embed_tokens + fsq 4 + stop 3)
                      # + 77(residual_lm 73 + lm_to_dit_proj 2 + res_to_dit_proj 2)
                      # + 78(feat_encoder 76 + enc_to_lm_proj 2)


def collect(full_sd: dict, src_prefix: str, dst_prefix: str) -> dict[str, torch.Tensor]:
    """源前缀过滤 → strip → 统一前缀 → fp32/contiguous。"""
    sd = {
        f"{dst_prefix}{k.removeprefix(src_prefix)}": v.to(torch.float32).contiguous()
        for k, v in full_sd.items()
        if k.startswith(src_prefix)
    }
    assert sd, f"源 state_dict 中无 {src_prefix}* 键"
    return sd


def collect_dit_distill(path) -> dict[str, torch.Tensor]:
    """蒸馏 safetensors（estimator 裸键名）→ dit.* 统一前缀 + fp32。

    回归绊线：必须恰为 91 键，且 87 个非 cfg_mlp 键与 checkpoint estimator
    键集完全一致——防蒸馏 checkpoint 结构漂移静默混入。
    """
    raw = load_distill_state_dict(Path(path))
    assert len(raw) == DISTILL_DIT_TOTAL, f"蒸馏权重键数 {len(raw)} != {DISTILL_DIT_TOTAL}"
    cfg_keys = {k for k in raw if k.startswith("cfg_mlp.")}
    assert len(cfg_keys) == 4, f"cfg_mlp 键应为 4 个，实际 {sorted(cfg_keys)}"
    sd = {f"dit.{k}": v.to(torch.float32).contiguous() for k, v in raw.items()}
    return sd


def export(dit_weights=DISTILL_DIT_SAFETENSORS, output=None) -> None:
    default, other = UNIFIED_WEIGHTS_PATH, UNIFIED_DISTILL_WEIGHTS_PATH
    sources = ()
    if dit_weights:
        default, other = other, default
        sources = ((Path(dit_weights), DISTILL_DIT_SAFETENSORS),)
    out_path = guard_output(output or default, default, sources, reserved=(other,))
    out_path.parent.mkdir(parents=True, exist_ok=True)

    vae_payload = torch.load(AUDIOVAE_PTH, map_location="cpu", weights_only=True)
    print(f"audiovae.pth metadata.kwargs = {vae_payload['metadata']['kwargs']}")
    decoder_sd = collect(vae_payload["state_dict"], VAE_SRC_PREFIX, VAE_DST_PREFIX)

    lm_sd = load_orig_state_dict()

    if dit_weights is not None:
        dit_sd = collect_dit_distill(dit_weights)
        # 结构漂移绊线：非 cfg_mlp 键必须与 checkpoint estimator 键集一致
        base_dit_keys = {k.removeprefix(DIT_SRC_PREFIX) for k in lm_sd if k.startswith(DIT_SRC_PREFIX)}
        distill_base_keys = {k.removeprefix(DIT_DST_PREFIX) for k in dit_sd if not k.startswith("dit.cfg_mlp.")}
        assert distill_base_keys == base_dit_keys, (
            "蒸馏权重与 checkpoint estimator 键集不一致："
            f"仅蒸馏有 {sorted(distill_base_keys - base_dit_keys)[:5]}，"
            f"仅 checkpoint 有 {sorted(base_dit_keys - distill_base_keys)[:5]}"
        )
        expected_total = EXPECTED_TOTAL + 4
    else:
        dit_sd = collect(lm_sd, DIT_SRC_PREFIX, DIT_DST_PREFIX)
        expected_total = EXPECTED_TOTAL

    base_lm_sd = collect(lm_sd, LM_SRC_PREFIX, LM_DST_PREFIX)
    # embed_tokens（Prefill 文本嵌入）随统一管线导出；绊线保留
    embed_keys = [k for k in base_lm_sd if k.startswith("base_lm.embed_tokens.")]
    assert len(embed_keys) == 1, f"预期 1 个 embed_tokens 键，实际 {embed_keys}"
    assert base_lm_sd[embed_keys[0]].shape == (73448, 1024)

    fsq_sd = collect(lm_sd, FSQ_SRC_PREFIX, FSQ_DST_PREFIX)
    stop_sd: dict[str, torch.Tensor] = {}
    for prefix in STOP_PREFIXES:
        stop_sd.update(collect(lm_sd, prefix, prefix))
    residual_sd = collect(lm_sd, RESIDUAL_SRC_PREFIX, RESIDUAL_DST_PREFIX)
    dit_proj_sd: dict[str, torch.Tensor] = {}
    for prefix in DIT_PROJ_PREFIXES:
        dit_proj_sd.update(collect(lm_sd, prefix, prefix))
    feat_sd: dict[str, torch.Tensor] = {}
    for prefix in FEAT_PREFIXES:
        feat_sd.update(collect(lm_sd, prefix, prefix))

    for sd, name in (
        (decoder_sd, "decoder"),
        (dit_sd, "dit"),
        (base_lm_sd, "base_lm"),
        (fsq_sd, "fsq_layer"),
        (stop_sd, "stop"),
        (residual_sd, "residual_lm"),
        (dit_proj_sd, "dit_proj"),
        (feat_sd, "feat_encoder"),
    ):
        num_params = sum(v.numel() for v in sd.values())
        print(
            f"  {name}: {len(sd)} 个张量 / {num_params / 1e6:.2f}M 参数；键名示例: {list(sd)[:2]}"
        )

    unified = {**decoder_sd, **dit_sd, **base_lm_sd, **fsq_sd, **stop_sd,
               **residual_sd, **dit_proj_sd, **feat_sd}
    # 回归绊线：encoder 权重不得混入，总数必须与已验证口径一致
    assert not any(k.startswith("audio_vae.encoder.") for k in unified), "encoder 权不应出现在统一导出中"
    assert len(unified) == expected_total, f"统一权重张量数 {len(unified)} != {expected_total}"

    save_file(unified, str(out_path))
    num_params = sum(v.numel() for v in unified.values())
    size_mb = out_path.stat().st_size / 2**20
    print(
        f"已导出统一权重 → {out_path}: "
        f"{len(unified)} 个张量 / {num_params / 1e6:.2f}M 参数 ({size_mb:.1f} MB, fp32)"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--official", dest="dit_weights", action="store_const", const=None,
        help="使用官方 DiT，默认输出到 weights/official 目录",
    )
    mode.add_argument(
        "--dit-weights", type=Path, nargs="?", const=DISTILL_DIT_SAFETENSORS,
        help=f"CFG 蒸馏 DiT 检查点（默认 {DISTILL_DIT_SAFETENSORS}），默认输出到 weights/cfg/k12_single_v1 目录",
    )
    parser.set_defaults(dit_weights=DISTILL_DIT_SAFETENSORS)
    parser.add_argument("--output", type=Path, help="输出 safetensors 路径（默认按模式选择）")
    args = parser.parse_args()
    try:
        export(dit_weights=args.dit_weights, output=args.output)
    except OutputConflict as exc:
        parser.error(str(exc))



if __name__ == "__main__":
    main()
