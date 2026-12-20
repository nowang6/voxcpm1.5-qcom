#!/usr/bin/env python
"""阶段⑤ Feature Encoder 量化产物 模型级数值验证。

读取 quantization 产出的 unified GGUF，反量化 feat_encoder.*/enc_to_lm_proj.*
子树（VoxCPM1.5：78 张量，8 层），注入本仓 FeatureEncoderStep，与原仓库 fp32 参考
（VoxCPMLocEnc + enc_to_lm_proj）对照：

  1. mock 协议（tools.verify 腿 5 + 扩展）：randn pred_feat，
     (seed=0,T=1)（AR 单步）、(seed=1,T=7)（prompt 预填）、(seed=2..9,T=1)，
     报 feat_out / curr_embed 的 max|Δ| 与 Pearson；
  2. 真实数据开环：assets/mock/lm_steps.npz 的 AR 录制 pred_feat(N,4,64)
     逐帧 forward_step，对录制 feat_out/curr_embed golden 报 max|Δ| 与
     per-step cos（与 chain_m4 同口径）。步数 N 随夹具录制而定（VoxCPM1.5 夹具为 128），是真实 AR 链上⑤的
     实际输入分布，比 randn 更有代表性。

量化策略（项目决策，2026-09）：feat_encoder.*/enc_to_lm_proj.* 全 Q8_0，
1D norm/bias/special_token 透传（58 Q8_0 + 20 F16）。

阶段⑤"对齐 VoxCPM.cpp"的 Q4_0 基底实验档未过验收且现行 quantize.cpp 已无法产出，不再接受。

验收参考（curr_embed 直喂 BaseLM 24 层 → FSQ 网格步长 1/9≈0.111）：
  mock：curr_embed min Pearson ≥ 0.999 且 max|Δ| ≤ 5e-2；
  真实开环全步：curr_embed min cos ≥ 0.999。fp16 基线先行对照解读。

用法（在 model-export 的 .venv 下）:
    python ../quantization/validate_feat_encoder_q4_0.py \
        --gguf ../models/voxcpm1.5-0.5b-distill-unified-q4_0.gguf
    # fp16 舍入基线：
    python ../quantization/validate_feat_encoder_q4_0.py \
        --gguf ../models/voxcpm1.5-0.5b-distill-unified-fp16.gguf
"""
from __future__ import annotations

import argparse
import contextlib
import io
import sys
from pathlib import Path

import numpy as np

MODEL_EXPORT_DIR = Path(__file__).resolve().parent.parent / "model-export"
sys.path.insert(0, str(MODEL_EXPORT_DIR))

import torch
from feat import FeatureEncoderStep
from gguf import GGUFReader
from gguf.quants import dequantize
from tools.verify import build_orig_feat_encoder
from validate_prefill_q4_0 import checked_f16_groups, enc_config_from_gguf

EN_PREFIXES = ("feat_encoder.", "enc_to_lm_proj.")
NUM_EXPECTED = 78

# 8 层各 7 个矩阵，另有输入与输出投影。归一化、special_token 和偏置保持 F16。
EXPECT_FULL_Q8_0 = {"Q8_0": 58, "F16": 20}
# 阶段⑥ q4k_mlp 策略下 feat 子树直方图与 EXPECT_FULL_Q8_0 一致：feat MLP
# 曾实验 Q4_K，实测未过 ⑤ 验收（mock curr min Pearson 0.99895 < 0.999、
# 真实 181 步 min cos 0.99652 < 0.999），已回退 Q8_0（quantize.cpp 注释留档）


def load_enc_state_dict(reader: GGUFReader) -> tuple[dict[str, torch.Tensor], dict[str, int]]:
    """从 GGUF 反量化 Feature Encoder 子树，返回 (prefixed state_dict, 类型统计)。"""
    sd: dict[str, torch.Tensor] = {}
    stats: dict[str, int] = {}
    for t in reader.tensors:
        if not t.name.startswith(EN_PREFIXES):
            continue
        # gguf.quants.dequantize 输出已是 torch 顺序（reversed dims），实测核对过
        arr = dequantize(t.data, t.tensor_type)
        tensor = torch.from_numpy(np.ascontiguousarray(arr)).float()
        if t.name == "feat_encoder.special_token":
            # GGUF 内 ggml ne=[1024,1,1,1]（1D 视角），反量化后 shape [1024]，
            # reshape 回参数原形 [1,1,1,1024]（数据逐字节一致，仅维度元数据）
            tensor = tensor.reshape(1, 1, 1, -1)
        sd[t.name] = tensor
        stats[t.tensor_type.name] = stats.get(t.tensor_type.name, 0) + 1
    return sd, stats


def pearson(a: torch.Tensor, b: torch.Tensor) -> float:
    x = a.flatten().double()
    y = b.flatten().double()
    return float(torch.corrcoef(torch.stack([x, y]))[0, 1])


def cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    x = a.flatten().double()
    y = b.flatten().double()
    return float(torch.nn.functional.cosine_similarity(x, y, dim=0))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gguf", required=True, help="量化产物 GGUF 路径（q4_0 或 fp16 基线）")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--mock", default=str(Path(__file__).resolve().parent.parent / "assets" / "mock" / "lm_steps.npz"),
                    help="真实 AR 录制 golden（pred_feat/feat_out/curr_embed）")
    args = ap.parse_args()
    device = args.device

    print(f"[ENC-Q] 加载并反量化 {args.gguf} …")
    reader = GGUFReader(args.gguf)
    config = enc_config_from_gguf(reader)
    patch_size = reader.fields["voxcpm_dit_config_patch_size"].contents()
    sd, stats = load_enc_state_dict(reader)
    print(f"[ENC-Q] Feature Encoder 子树 {len(sd)} 张量: {dict(sorted(stats.items()))}")
    assert len(sd) == NUM_EXPECTED, f"预期 {NUM_EXPECTED} 个 Feature Encoder 张量，实得 {len(sd)}"
    if "Q4_0" in stats or "Q8_0" in stats or "Q4_K" in stats:
        groups = checked_f16_groups(reader)
        expected = {"Q8_0": 57, "F16": 21} if "enc-proj" in groups else EXPECT_FULL_Q8_0
        assert stats == expected, f"类型直方图 {stats} ≠ 预期 {expected}"
    else:
        print("[ENC-Q] 未检出量化张量，按 fp16 舍入基线口径运行")

    print(f"[ENC-Q] 构造 FeatureEncoderStep 并注入反量化权重（device={device}）…")
    mine = FeatureEncoderStep(config)
    mine.load_state_dict(sd, strict=True)
    mine.to(device=device, dtype=torch.float32)
    mine.eval()

    print("[ENC-Q] 加载原仓库 VoxCPMLocEnc + enc_to_lm_proj（fp32 参考）…")
    orig_enc, orig_proj = build_orig_feat_encoder(device=device)

    # ---- 1. mock 协议（tools.verify 腿 5 + 扩展 seed=2..9 增大统计量） ----
    print("\n[ENC-Q] ---- mock 协议（randn pred_feat） ----")
    worst = {"feat": 0.0, "curr": 0.0}
    worst_pearson = {"feat": 1.0, "curr": 1.0}
    cases = [(0, 1), (1, 7)] + [(s, 1) for s in range(2, 10)]  # T=1 AR 单步；T=7 prompt 预填
    for seed, t_patches in cases:
        gen = torch.Generator().manual_seed(seed)
        pred_feat = torch.randn(1, t_patches, patch_size, config.in_dim, generator=gen).to(device)

        with torch.no_grad():
            feat_mine = mine.feat_encoder(pred_feat)
            curr_mine = mine.enc_to_lm_proj(feat_mine)
        # 原实现 RMSNorm 有 debug print 且无 no_grad，前向期间抑制 stdout 并关梯度
        with contextlib.redirect_stdout(io.StringIO()), torch.no_grad():
            feat_ref = orig_enc(pred_feat)
            curr_ref = orig_proj(feat_ref)

        d = {
            "feat": float((feat_mine - feat_ref).abs().max()),
            "curr": float((curr_mine - curr_ref).abs().max()),
        }
        p = {
            "feat": pearson(feat_mine, feat_ref),
            "curr": pearson(curr_mine, curr_ref),
        }
        for k in worst:
            worst[k] = max(worst[k], d[k])
        for k in worst_pearson:
            worst_pearson[k] = min(worst_pearson[k], p[k])
        print(
            f"[ENC-Q] seed={seed} T={t_patches}: "
            f"feat|Δ|={d['feat']:.3e}(r={p['feat']:.5f}) "
            f"curr|Δ|={d['curr']:.3e}(r={p['curr']:.5f})"
        )

    print("\n[ENC-Q] mock 汇总（10 组对拍）:")
    print(f"  feat_out  max|Δ| = {worst['feat']:.4e}  min Pearson = {worst_pearson['feat']:.5f}")
    print(f"  curr_embed max|Δ| = {worst['curr']:.4e}  min Pearson = {worst_pearson['curr']:.5f}")

    # ---- 2. 真实数据开环（lm_steps.npz AR 录制全步） ----
    mock_path = Path(args.mock)
    if not mock_path.exists():
        print(f"\n[ENC-Q] 跳过真实开环（找不到 {mock_path}）")
        return
    data = np.load(mock_path)
    pred_feat_np = data["pred_feat"]  # (N, 4, 64)
    golden_feat = torch.from_numpy(data["feat_out"])  # (N, 1024)
    golden_curr = torch.from_numpy(data["curr_embed"])  # (N, 1024)
    n_steps = pred_feat_np.shape[0]

    print(f"\n[ENC-Q] ---- 真实开环（{mock_path.name}，{n_steps} 步 AR 录制） ----")
    feat_outs = torch.empty(n_steps, 1024)
    curr_outs = torch.empty(n_steps, 1024)
    for i in range(n_steps):
        pf = torch.from_numpy(pred_feat_np[i]).unsqueeze(0).to(device)  # [1,4,64]
        with torch.no_grad():
            feat_outs[i] = mine.feat_encoder(pf.unsqueeze(1))[0, 0].cpu()
            curr_outs[i] = mine.forward_step(pf).cpu()

    for name, out, golden in (("feat_out", feat_outs, golden_feat), ("curr_embed", curr_outs, golden_curr)):
        max_d = float((out - golden).abs().max())
        cos = [cosine(out[i], golden[i]) for i in range(n_steps)]
        cos_min, cos_mean = min(cos), sum(cos) / len(cos)
        print(
            f"  {name:>10}: max|Δ| = {max_d:.4e}  "
            f"min cos = {cos_min:.5f}  mean cos = {cos_mean:.5f}  (n={n_steps})"
        )

    print(
        "\n[ENC-Q] 验收参考：mock curr_embed max|Δ| ≤ 5e-2 且 min Pearson ≥ 0.999；"
        "真实开环全步 curr_embed min cos ≥ 0.999"
    )


if __name__ == "__main__":
    main()
