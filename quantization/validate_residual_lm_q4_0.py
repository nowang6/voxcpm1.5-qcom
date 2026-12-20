#!/usr/bin/env python
"""阶段④ Residual LM 量化产物 模型级数值验证。

读取 quantization 产出的 unified GGUF（q4_0 策略产物：residual_lm 全 Q8_0 +
lm_to_dit_proj/res_to_dit_proj Q8_0，norm/bias 透传），反量化
residual_lm.*/lm_to_dit_proj.*/res_to_dit_proj.* 子树（VoxCPM1.5：77 张量；0.5B 为 59），
注入本仓 ResidualLMStep，复刻 tools.verify 腿 4 的 mock 协议
（T_past ∈ {0,10,50,100} × 链式 2 步、相同 seed 的 randn fsq_lm_hidden /
randn input_embed / randn past_kv），与原仓库 fp32 参考
（MiniCPMModel(8 层).forward_step + lm_to_dit_proj/res_to_dit_proj mu 拼接）
对照，报告 residual_hidden / mu / kv_cache 的 max|Δ| 与 Pearson。

VoxCPM-0.5B 最终产物（residual_lm 全 Q8_0）历史实测汇总（8 组对拍最大值；1.5 实测见 QA §6.2）：
  res  max|Δ|=1.75e-02  min Pearson=0.99999
  mu   max|Δ|=2.16e-02  min Pearson=0.99998（参照：fp16 基线 9.5e-07）
  kv   max|Δ|=2.68e-02

用法（在 model-export 的 .venv 下）:
    python ../quantization/validate_residual_lm_q4_0.py \
        --gguf ../models/voxcpm1.5-0.5b-distill-unified-q4_0.gguf
"""
from __future__ import annotations

import argparse
import contextlib
import io
import sys
from pathlib import Path

MODEL_EXPORT_DIR = Path(__file__).resolve().parent.parent / "model-export"
sys.path.insert(0, str(MODEL_EXPORT_DIR))

import numpy as np
import torch
from gguf import GGUFReader
from gguf.quants import dequantize
from lm import ResidualLMStep
from tools.verify import _fill_mock_kv, build_orig_residual_lm_parts
from validate_prefill_q4_0 import lm_config_from_gguf

RES_PREFIXES = ("residual_lm.", "lm_to_dit_proj.", "res_to_dit_proj.")


def load_res_state_dict(reader: GGUFReader) -> tuple[dict[str, torch.Tensor], dict[str, int]]:
    """从 GGUF 反量化 Residual LM 子树，返回 (prefixed state_dict, 类型统计)。"""
    sd: dict[str, torch.Tensor] = {}
    stats: dict[str, int] = {}
    for t in reader.tensors:
        if not t.name.startswith(RES_PREFIXES):
            continue
        # gguf.quants.dequantize 输出已是 torch 顺序（reversed dims），实测核对过
        arr = dequantize(t.data, t.tensor_type)
        sd[t.name] = torch.from_numpy(np.ascontiguousarray(arr)).float()
        stats[t.tensor_type.name] = stats.get(t.tensor_type.name, 0) + 1
    return sd, stats


def pearson(a: torch.Tensor, b: torch.Tensor) -> float:
    x = a.flatten().double()
    y = b.flatten().double()
    return float(torch.corrcoef(torch.stack([x, y]))[0, 1])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gguf", required=True, help="q4_0 量化产物 GGUF 路径")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    device = args.device

    print(f"[RES-Q] 加载并反量化 {args.gguf} …")
    reader = GGUFReader(args.gguf)
    config = lm_config_from_gguf(reader)
    sd, stats = load_res_state_dict(reader)
    print(f"[RES-Q] Residual LM 子树 {len(sd)} 张量: {dict(sorted(stats.items()))}")
    assert len(sd) == 77, f"预期 77 个 Residual LM 张量（VoxCPM1.5），实得 {len(sd)}"

    print(f"[RES-Q] 构造 ResidualLMStep 并注入反量化权重（device={device}）…")
    mine = ResidualLMStep(config)
    mine.load_state_dict(sd, strict=True)
    mine.to(device=device, dtype=torch.float32)
    mine.eval()
    mine.setup_cache(batch_size=1, device=device)

    print("[RES-Q] 加载原仓库 fp32 参考（MiniCPMModel(8 层) + dit_proj）…")
    orig_res, orig_lm_proj, orig_res_proj, max_length = build_orig_residual_lm_parts(device=device)
    orig_res.setup_cache(1, max_length, torch.device(device), torch.float32)

    num_layers = mine.config.residual_num_hidden_layers
    worst = {"res": 0.0, "mu": 0.0, "kv": 0.0}
    worst_pearson = {"res": 1.0, "mu": 1.0}
    for t_past in (0, 10, 50, 100):  # 与 tools.verify 腿 4 完全相同的协议
        for step_i in range(2):
            gen = torch.Generator().manual_seed(t_past * 100 + step_i)
            fsq_lm_hidden = torch.randn(1, config.hidden_size, generator=gen).to(device)
            input_embed = torch.randn(1, config.hidden_size, generator=gen).to(device)
            position_id = torch.tensor([t_past + step_i]).to(device)

            if step_i == 0:
                mine.residual_lm.kv_cache.kv_cache.zero_()
                orig_res.kv_cache.kv_cache.zero_()
                _fill_mock_kv(mine.residual_lm.kv_cache, t_past, seed=t_past, num_layers=num_layers,
                              nkv=config.num_key_value_heads, head_dim=config.head_dim)
                _fill_mock_kv(orig_res.kv_cache, t_past, seed=t_past, num_layers=num_layers,
                              nkv=config.num_key_value_heads, head_dim=config.head_dim)

            out = mine.forward_step(fsq_lm_hidden, input_embed, position_id)
            # 原实现 RMSNorm 有 debug print 且无 no_grad，前向期间抑制 stdout 并关梯度
            with contextlib.redirect_stdout(io.StringIO()), torch.no_grad():
                res_ref = orig_res.forward_step(fsq_lm_hidden + input_embed, position_id)
                mu_ref = orig_lm_proj(fsq_lm_hidden) + orig_res_proj(res_ref)

            kv_mine = mine.residual_lm.kv_cache.kv_cache
            kv_ref = orig_res.kv_cache.kv_cache
            d = {
                "res": float((out["residual_hidden"] - res_ref).abs().max()),
                "mu": float((out["mu"] - mu_ref).abs().max()),
                "kv": float((kv_mine - kv_ref).abs().max()),
            }
            p = {
                "res": pearson(out["residual_hidden"], res_ref),
                "mu": pearson(out["mu"], mu_ref),
            }
            for k in worst:
                worst[k] = max(worst[k], d[k])
            for k in worst_pearson:
                worst_pearson[k] = min(worst_pearson[k], p[k])
            print(
                f"[RES-Q] T_past={t_past:>3} step{step_i}: "
                f"res|Δ|={d['res']:.3e}(r={p['res']:.5f}) "
                f"mu|Δ|={d['mu']:.3e}(r={p['mu']:.5f}) "
                f"kv|Δ|={d['kv']:.3e}"
            )

    print("\n[RES-Q] ========== 汇总（8 组对拍最大值） ==========")
    for k in ("res", "mu", "kv"):
        line = f"  {k:>3}: max|Δ| = {worst[k]:.4e}"
        if k in worst_pearson:
            line += f"  min Pearson = {worst_pearson[k]:.5f}"
        print(line)


if __name__ == "__main__":
    main()
