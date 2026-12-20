#!/usr/bin/env python
"""阶段③ Base LM 量化产物 模型级数值验证。

读取 quantization 产出的 unified GGUF（q4_0 策略产物：base_lm 全 Q8_0 +
AudioVAE 与 DiT 离线混合精度），反量化 base_lm.*/fsq_layer.*/stop_*
子树（224 张量），注入本仓 BaseLMStep，复刻 tools.verify 腿 3 的 mock 协议
（T_past ∈ {0,10,50,100} × 链式 2 步、相同 seed 的 randn embed / randn
past_kv），与原仓库 fp32 参考（MiniCPMModel.forward_step + fsq_layer +
stop 头）对照，报告 raw_hidden / fsq_hidden / stop_logits / kv_cache 的
max|Δ| 与 Pearson。

VoxCPM-0.5B 历史产物（base_lm 全 Q8_0）实测汇总（8 组对拍最大值）：
  raw  max|Δ|=1.05e-01  min Pearson=0.99983
  fsq  max|Δ|=3.46e-02（< 1/3 FSQ 网格步长 1/9）  min Pearson=0.99795
  stop max|Δ|=1.08e-01  min Pearson=1.00000
  kv   max|Δ|=6.33e-02

用法（在 model-export 的 .venv 下）:
    python ../quantization/validate_base_lm_q4_0.py \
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
import torch.nn.functional as F
from gguf import GGUFReader
from gguf.quants import dequantize
from lm import BaseLMStep
from tools.verify import _fill_mock_kv, build_orig_base_lm_parts
from validate_prefill_q4_0 import lm_config_from_gguf

LM_PREFIXES = ("base_lm.", "fsq_layer.", "stop_proj.", "stop_head.")


def load_lm_state_dict(reader: GGUFReader) -> tuple[dict[str, torch.Tensor], dict[str, int]]:
    """从 GGUF 反量化 Base LM 子树，返回 (prefixed state_dict, 类型统计)。

    embed_tokens（阶段⑤' 随 GGUF 导出，量化侧 Q8_0）不参与单步前向，过滤掉
    （本脚本用 vocab_size=0 构造 BaseLMStep，避免 287 MiB 冗余加载）。
    """
    sd: dict[str, torch.Tensor] = {}
    stats: dict[str, int] = {}
    for t in reader.tensors:
        if not t.name.startswith(LM_PREFIXES):
            continue
        if t.name.startswith("base_lm.embed_tokens."):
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

    print(f"[Q4] 加载并反量化 {args.gguf} …")
    reader = GGUFReader(args.gguf)
    config = lm_config_from_gguf(reader)
    sd, stats = load_lm_state_dict(reader)
    print(f"[Q4] Base LM 子树 {len(sd)} 张量: {dict(sorted(stats.items()))}")
    assert len(sd) == 224, f"预期 224 个 LM 张量，实得 {len(sd)}"

    print(f"[Q4] 构造 BaseLMStep 并注入反量化权重（device={device}）…")
    mine = BaseLMStep(config.model_copy(update={"vocab_size": 0}))  # 单步验证不含 embed_tokens（已过滤）
    mine.load_state_dict(sd, strict=True)
    mine.to(device=device, dtype=torch.float32)
    mine.eval()
    mine.setup_cache(batch_size=1, device=device)

    print("[Q4] 加载原仓库 fp32 参考（MiniCPMModel + fsq_layer + stop 头）…")
    orig_lm, orig_fsq, orig_stop_proj, orig_stop_head, max_length = build_orig_base_lm_parts(device=device)
    orig_lm.setup_cache(1, max_length, torch.device(device), torch.float32)

    worst = {"raw": 0.0, "fsq": 0.0, "stop": 0.0, "kv": 0.0}
    worst_pearson = {"raw": 1.0, "fsq": 1.0, "stop": 1.0}
    for t_past in (0, 10, 50, 100):  # 与 tools.verify 腿 3 完全相同的协议
        for step_i in range(2):
            gen = torch.Generator().manual_seed(t_past * 100 + step_i)
            input_embed = torch.randn(1, config.hidden_size, generator=gen).to(device)
            position_id = torch.tensor([t_past + step_i]).to(device)

            if step_i == 0:
                mine.base_lm.kv_cache.kv_cache.zero_()
                orig_lm.kv_cache.kv_cache.zero_()
                _fill_mock_kv(mine.base_lm.kv_cache, t_past, seed=t_past, num_layers=config.num_hidden_layers,
                              nkv=config.num_key_value_heads, head_dim=config.head_dim)
                _fill_mock_kv(orig_lm.kv_cache, t_past, seed=t_past, num_layers=config.num_hidden_layers,
                              nkv=config.num_key_value_heads, head_dim=config.head_dim)

            out = mine.forward_step(input_embed, position_id)
            with contextlib.redirect_stdout(io.StringIO()), torch.no_grad():
                raw_ref = orig_lm.forward_step(input_embed, position_id)
                fsq_ref = orig_fsq(raw_ref)
                stop_ref = orig_stop_head(F.silu(orig_stop_proj(fsq_ref)))

            kv_mine = mine.base_lm.kv_cache.kv_cache
            kv_ref = orig_lm.kv_cache.kv_cache
            d = {
                "raw": float((out["raw_hidden"] - raw_ref).abs().max()),
                "fsq": float((out["fsq_hidden"] - fsq_ref).abs().max()),
                "stop": float((out["stop_logits"] - stop_ref).abs().max()),
                "kv": float((kv_mine - kv_ref).abs().max()),
            }
            p = {
                "raw": pearson(out["raw_hidden"], raw_ref),
                "fsq": pearson(out["fsq_hidden"], fsq_ref),
                "stop": pearson(out["stop_logits"], stop_ref),
            }
            for k in worst:
                worst[k] = max(worst[k], d[k])
            for k in worst_pearson:
                worst_pearson[k] = min(worst_pearson[k], p[k])
            print(
                f"[Q4] T_past={t_past:>3} step{step_i}: "
                f"raw|Δ|={d['raw']:.3e}(r={p['raw']:.5f}) "
                f"fsq|Δ|={d['fsq']:.3e}(r={p['fsq']:.5f}) "
                f"stop|Δ|={d['stop']:.3e}(r={p['stop']:.5f}) "
                f"kv|Δ|={d['kv']:.3e}"
            )

    print("\n[Q4] ========== 汇总（8 组对拍最大值） ==========")
    for k in ("raw", "fsq", "stop", "kv"):
        line = f"  {k:>4}: max|Δ| = {worst[k]:.4e}"
        if k in worst_pearson:
            line += f"  min Pearson = {worst_pearson[k]:.5f}"
        print(line)


if __name__ == "__main__":
    main()
