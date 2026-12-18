#!/usr/bin/env python
"""阶段⑤' Prompt Prefill 量化产物 模型级数值验证（双轨口径）。

读取 quantization 产出的 unified GGUF（q4_0 策略产物：base_lm 含 embed_tokens
全 Q8_0 + residual_lm/feat_encoder 全 Q8_0 + dit 保 F16），反量化 prefill 子树
（base_lm.*/fsq_layer.*/stop_* + residual_lm.*/dit_proj + feat_encoder.*/enc_to_lm_proj，
共 326 张量，含阶段⑤' 唯一新增的 base_lm.embed_tokens.weight [73448,1024]），
注入本仓 PromptPrefill（组合 BaseLMStep + ResidualLMStep + FeatureEncoderStep，
无自有参数；与 ③ 脚本不同，embed_tokens 不过滤、vocab_size 取自 GGUF KV）。

量化策略（项目决策，2026-09）：embed_tokens ⑤' 定 Q8_0；阶段⑩ --embed-q4-k
实验（Q4_K 裸量化）实测未过主验收轨（8/14 项超差 1.2~1.8×），在役维持 Q8_0，
脚本保留双口径识别（--embed-q4-k 实验产物直方图 + Q4_K 块级门槛档）；
base_lm/residual_lm/feat_encoder 尊重 ③④⑤ 单步结论维持 Q8_0。

主验收轨（真实数据，--fp16 提供同代码 fp16 对照模型）：
  用 assets/mock/prefill.npz 的原仓真实录制输入（T=130，真实文本 token +
  真实音频 latent）对拍 q4_0 产物 vs fp16 输入模型（同代码同精度，隔离
  纯量化噪声），比较九个中间量 + 双 KV + prefill→单步缝合。
  实测（2026-09-18，q4_0 产物）：enc_raw max|Δ|=2.05（参考幅值 ±2477，
  相对 ~0.1%）r=0.999988；lm_hidden 1.4e-2；residual_hidden 6.1e-2；
  base/res_kv 0.10/0.13；缝 mu 3.3e-2 r=0.99992。全门槛通过。

压力测试轨（mock 腿 6，信息级）：复刻 tools.verify 腿 6 的 mock 协议
  （randn text_ids + randn prompt latent，vs 原仓库 fp32 参考）。已知结论：
  base_lm Q8_0 权重误差（相对 ≤0.42%，Q8_0 正常水平）在 mock 分布外输入
  （randn 词表 token + randn latent）下经 24 层全序列注意力混沌放大——
  case0（含 prompt）enc_raw max|Δ|~3.5e+02、Pearson~0.76、base_kv~15；
  case1/case2 中等（4.5~21，r≈0.998）。根因：enc_raw 存在 ±2477 的
  massive activation 通道，任何部分 F16 组合（attn/MLP/embed 逐一替换
  均无效）都无法消除，仅 base_lm 全 2D F16 可修复（+321MiB）。真实分布
  输入不受影响（主验收轨），单步 decode 口径（③④⑤ 验证）亦不触发。
  本轨保留结构断言（协议一致性）+ 统计记录，数值不作门槛。

embed_tokens 块级专项（--fp16）：Q8_0 反量化 vs fp16 输入逐行对照，
  实测 max|Δ|=9.6e-4（Q8_0 理论上界 amax/254 的量级内）；Q4_K 档（阶段⑩
  实验产物）max|Δ|=8.46e-3（理论上界 ~amax/30）。

用法（在 model-export 的 .venv 下）:
    python ../quantization/validate_prefill_q4_0.py \
        --gguf ../models/voxcpm-0.5b-unified-q4_0.gguf
    # fp16 舍入基线（主验收轨自对照，应全零）：
    python ../quantization/validate_prefill_q4_0.py \
        --gguf ../models/voxcpm-0.5b-unified-fp16.gguf
"""
from __future__ import annotations

import argparse
import contextlib
import io
import re
import sys
from pathlib import Path

MODEL_EXPORT_DIR = Path(__file__).resolve().parent.parent / "model-export"
sys.path.insert(0, str(MODEL_EXPORT_DIR))

import numpy as np
import torch
from feat import FeatureEncoderStep
from gguf import GGUFReader
from gguf.quants import dequantize
from lm import BaseLMStep, LmConfig, PromptPrefill, ResidualLMStep, build_prefill_inputs
from tools.verify import (
    build_orig_base_lm_parts,
    build_orig_feat_encoder,
    build_orig_residual_lm_parts,
)

BASE_PREFIXES = ("base_lm.", "fsq_layer.", "stop_proj.", "stop_head.")   # ③ + ⑤' embed_tokens
RES_PREFIXES = ("residual_lm.", "lm_to_dit_proj.", "res_to_dit_proj.")   # ④
ENC_PREFIXES = ("feat_encoder.", "enc_to_lm_proj.")                      # ⑤

NUM_BASE, NUM_RES, NUM_ENC = 225, 59, 42  # base 含 ⑤' embed_tokens（224 + 1）
NUM_EXPECTED = NUM_BASE + NUM_RES + NUM_ENC  # 326

FSQ_GRID = 1.0 / 9.0   # 0.1111，格点翻转判定阈值的一半为 1/18
FSQ_HALF = FSQ_GRID / 2.0

# 全文件类型直方图（468 张量）：13 audio_vae 普通卷积核 Q4_0 + 258 Q8_0
# （= ③④⑤ 旧 244 + base_lm.embed_tokens 1 + 阶段⑧ audio_vae 转置卷积 4 +
#  阶段⑨ dit SwiGLU MLP layers1..3 共 9）+ 197 F16（dit 其余 2D 42 +
# audio_vae 74 + 1D 透传 81）。阶段⑩ 实测 embed_tokens Q4_K 未过主验收轨，
# 在役维持 Q8_0（= 阶段⑨ 口径）。
EXPECT_FULL_HISTOGRAM = {"Q4_0": 13, "Q8_0": 258, "F16": 197}
# 326 张量子树：Q8_0 245 = base 组 171（base_lm 168 + embed_tokens 1 + fsq 2）
#   + residual 组 44（residual_lm 42 + dit_proj 2）+ feat 组 30；
#   F16 81 = base 组 54（norm 49 + fsq bias 2 + stop 3）+ residual 组 15 + feat 组 12
EXPECT_SUBTREE_HISTOGRAM = {"Q8_0": 245, "F16": 81}

# CFG 蒸馏版 DiT 带 cfg_mlp 4 张量（F16 透传，全文件 468 → 472）；半套（1–3 张量）
# 是导出/量化事故，与推理侧 unified-cfm 的 use_distill ⟺ cfg_mlp 4 键校验同构
DISTILL_NAME_PREFIX = "dit.cfg_mlp."


def count_distill_extra(names) -> int:
    """统计 dit.cfg_mlp.* 张量数（0=官方口径，4=CFG 蒸馏口径），半套即断言。"""
    n = sum(1 for name in names if name.startswith(DISTILL_NAME_PREFIX))
    assert n in (0, 4), f"dit.cfg_mlp.* 仅 {n}/4 张量，半套是导出/量化事故"
    return n

# 阶段⑩ 实验（--embed-q4-k，未过主验收轨仅存档）：embed_tokens → Q4_K，
# 其余同在役口径。
EXPECT_FULL_HISTOGRAM_EMBED_Q4K = {"Q4_0": 13, "Q4_K": 1, "Q8_0": 257, "F16": 197}
EXPECT_SUBTREE_HISTOGRAM_EMBED_Q4K = {"Q4_K": 1, "Q8_0": 244, "F16": 81}

# 阶段⑥ q?k_mlp 策略族（base_lm + residual_lm 的 MLP → Q4_K/Q5_K/Q6_K）：
# MLP 张量自 Q8_0 移出（无层保护 90 张量，--mlp-q8-layers 保护 6 张量/层组）；
# attn q/k/v/o_proj、embed_tokens、fsq/stop 不变（embed 冻结在阶段⑥ Q8_0
# 口径）；feat MLP 实验未过 ⑤ 验收回退 Q8_0。K 张量数参数化 + 名称结构
# 断言双重核对。
Q4K_MLP_K_TYPES = ("Q4_K", "Q5_K", "Q6_K")
Q4K_MLP_NAME_PATTERN = re.compile(
    r"^(base_lm|residual_lm)\.layers\.\d+\.mlp\.(gate|up|down)_proj\.weight$"
)


def mlp_k_type_in(full_stats: dict[str, int]) -> str | None:
    """q?k_mlp 实验族判定：K 类型计数 > 1（= 除 embed_tokens 外还有 MLP 张量）。"""
    return next((k for k in Q4K_MLP_K_TYPES if full_stats.get(k, 0) > 1), None)


def expected_histograms(
    full_stats: dict[str, int], distill_extra: int = 0
) -> tuple[dict[str, int], dict[str, int]]:
    f16 = 197 + distill_extra
    if full_stats.get("Q4_K") == 1 and mlp_k_type_in(full_stats) is None:
        return {**EXPECT_FULL_HISTOGRAM_EMBED_Q4K, "F16": f16}, EXPECT_SUBTREE_HISTOGRAM_EMBED_Q4K
    k_type = mlp_k_type_in(full_stats)
    if k_type is None:
        return {**EXPECT_FULL_HISTOGRAM, "F16": f16}, EXPECT_SUBTREE_HISTOGRAM
    n = full_stats[k_type]
    return (
        {"Q4_0": 13, k_type: n, "Q8_0": 258 - n, "F16": f16},
        {k_type: n, "Q8_0": 245 - n, "F16": 81},
    )

CASES = [(0, 17, 7), (1, 6, 0)]        # tools.verify 腿 6 协议，seed 生成顺序逐行一致
EXT_CASES = [(2, 33, 15), (3, 9, 0)]   # --extend：长序列统计误差随 T 叠加

# 主验收轨门槛（2026-09-18 按实测校准，含余量；(max|Δ| 上界, min Pearson)）。
# 绝对门槛相对真实输入幅值解释（enc_raw 参考幅值 ±2477，2.05 ≈ 0.1%）。
# ---- L1 主验收轨门槛：相对判据（2026-09-20 判据形式变更，中等档） ----------
# 判据：(max|Δ| ≤ rel × 参考幅值, min Pearson)，另加灾难护栏 REAL_CATASTROPHIC_REL。
# 参考幅值 = 对照（fp16）侧输出的 abs().max()，运行时动态取。
#
# 为什么相对化：绝对 max|Δ| 门槛与夹具幅值强耦合——enc 门槛 3.0 在两次夹具
# （enc 幅值 ±2477 → 195）之间占用从 0.08% 漂到 68%，是 lm_hidden 擦碰（§6.1）
# 与 L2 base_kv/seam 失准（§6.6）的共同机制。rel = 旧绝对门槛 ÷ 钉定夹具
# （FIXTURE_SEED=20260920）参考幅值，等值换算：钉定夹具上验收水平与旧绝对
# 门槛严格一致（逐项占用不变），仅消除未来夹具幅值平移的耦合。
# 依据与换算表：docs/quantization-qa.md §6.1。
REAL_GATES = {
    "feat_embed": (4.9e-3, 0.9999),        # 1.0e-2 ÷ 2.042
    "combined_embed": (4.9e-3, 0.9999),
    "enc_outputs_raw": (1.54e-2, 0.9998),  # 3.0    ÷ 194.7（≈1.5%）
    "enc_outputs": (1.54e-2, 0.9998),
    "lm_hidden": (1.91e-2, 0.999),         # 3.0e-2 ÷ 1.570（2026-09-20 重校准水平，§6.1）
    "residual_inputs": (1.54e-2, 0.9998),
    "residual_outputs": (6.4e-3, 0.9998),  # 3.0e-1 ÷ 46.98
    "residual_hidden": (3.7e-3, 0.9998),   # 8.0e-2 ÷ 21.39
}
REAL_KV_GATES = {"base_kv": 1.05e-2, "res_kv": 1.6e-2}  # 0.15÷14.2、0.2÷12.5
REAL_SEAM_GATES = {
    "seam_raw": (1.37e-2, 0.998),          # 5.0e-2 ÷ 3.651
    "seam_fsq": (2.05e-2, 0.998),          # 4.0e-2 ÷ 1.947
    "seam_stop": (2.54e-2, 0.998),         # 1.5e-1 ÷ 5.899
    "seam_res": (1.17e-2, 0.998),          # 6.0e-2 ÷ 5.109
    "seam_mu": (1.02e-2, 0.998),           # 5.0e-2 ÷ 4.921
}
REAL_CATASTROPHIC_REL = 0.10  # 灾难护栏：max|Δ| > 10% 参考幅值直接 FAIL（防整体崩坏，正常量化 ≤2.6%）


def load_prefill_state_dict(
    gguf_path: str,
) -> tuple[dict[str, torch.Tensor], dict[str, int], dict[str, int], GGUFReader]:
    """遍历全文件记类型直方图；命中 prefill 子树的张量反量化注入。"""
    reader = GGUFReader(gguf_path)
    sd: dict[str, torch.Tensor] = {}
    full_stats: dict[str, int] = {}
    subtree_stats: dict[str, int] = {}
    for t in reader.tensors:
        full_stats[t.tensor_type.name] = full_stats.get(t.tensor_type.name, 0) + 1
        if not t.name.startswith(BASE_PREFIXES + RES_PREFIXES + ENC_PREFIXES):
            continue
        # gguf.quants.dequantize 输出已是 torch 顺序（reversed dims），实测核对过
        arr = dequantize(t.data, t.tensor_type)
        tensor = torch.from_numpy(np.ascontiguousarray(arr)).float()
        if t.name == "feat_encoder.special_token":
            # GGUF 内 ggml ne=[1024,1,1,1]（1D 视角），reshape 回参数原形 [1,1,1,1024]
            tensor = tensor.reshape(1, 1, 1, -1)
        sd[t.name] = tensor
        subtree_stats[t.tensor_type.name] = subtree_stats.get(t.tensor_type.name, 0) + 1
    return sd, full_stats, subtree_stats, reader


def lm_config_from_gguf(reader: GGUFReader) -> LmConfig:
    """从 GGUF KV 元数据构建 LmConfig（缺失字段回退默认值），不硬编码。"""

    def kv(key: str, default: int) -> int:
        field = reader.fields.get(f"voxcpm_lm_config_{key}")
        if field is None:
            return default
        try:
            return int(field.contents())
        except Exception:  # noqa: BLE001 —— 字段解析失败回退默认值
            return default

    return LmConfig(
        vocab_size=kv("vocab_size", 73448),
        audio_start_token=kv("audio_start_token", 101),
        scale_emb=kv("scale_emb", 12),
        use_mup=bool(kv("use_mup", 0)),
        max_length=kv("max_length", 4096),
    )


def build_prefill(sd: dict[str, torch.Tensor], config: LmConfig, device: str) -> PromptPrefill:
    """按前缀分三组注入 BaseLMStep / ResidualLMStep / FeatureEncoderStep 并装配。"""
    base_sd = {k: v for k, v in sd.items() if k.startswith(BASE_PREFIXES)}
    res_sd = {k: v for k, v in sd.items() if k.startswith(RES_PREFIXES)}
    enc_sd = {k: v for k, v in sd.items() if k.startswith(ENC_PREFIXES)}
    assert len(base_sd) == NUM_BASE, f"base 组预期 {NUM_BASE}，实得 {len(base_sd)}"
    assert len(res_sd) == NUM_RES, f"residual 组预期 {NUM_RES}，实得 {len(res_sd)}"
    assert len(enc_sd) == NUM_ENC, f"feat 组预期 {NUM_ENC}，实得 {len(enc_sd)}"

    base = BaseLMStep(LmConfig(vocab_size=config.vocab_size, max_length=config.max_length))
    base.load_state_dict(base_sd, strict=True)
    residual = ResidualLMStep(config)
    residual.load_state_dict(res_sd, strict=True)
    feat = FeatureEncoderStep()
    feat.load_state_dict(enc_sd, strict=True)
    mine = PromptPrefill(base=base, residual=residual, feat=feat, config=config)
    return mine.to(device=device, dtype=torch.float32).eval()


def load_embed_tokens(gguf_path: str) -> torch.Tensor:
    reader = GGUFReader(gguf_path)
    for t in reader.tensors:
        if t.name == "base_lm.embed_tokens.weight":
            arr = dequantize(t.data, t.tensor_type)
            return torch.from_numpy(np.ascontiguousarray(arr)).float()
    raise KeyError(f"{gguf_path} 中未找到 base_lm.embed_tokens.weight")


def embed_tokens_block_check(q_gguf: str, fp16_gguf: str) -> None:
    """块级专项（唯一新增张量）：反量化 vs fp16 输入的逐行对照。

    Q8_0 理论上界 amax/254（阶段⑤'）；Q4_K 理论上界 ~amax/30（per-256
    6-bit scale + per-16 子块 6-bit min，阶段⑩）；近零幅值行（amin 量级
    ~1e-7，fp16 亚常规区）逐行 cos 可能失真，按行幅值分层统计。
    门槛按量化类型分档。Q4_K 的逐行 cos 整体下移是 4-bit 步长的固有结果
    （max|Δ|/amax 实测 3.4e-2 = 理论 1/30；行能量相对误差 = sqrt(2(1-cos))，
    cos 0.9948 ↔ ~10%），cos 门槛按实测水平校准、只作结构健全性检查
    （排除整行损坏/近正交的格式错误）；操作面验收以主验收轨 REAL_GATES 为准。
    """
    reader = GGUFReader(q_gguf)
    t = next(t for t in reader.tensors if t.name == "base_lm.embed_tokens.weight")
    q_type = t.tensor_type.name
    gates = {
        "Q8_0": (2.0e-2, 0.9999),   # 阶段⑤'（max|Δ|, 主幅值行 cos min）
        "Q4_K": (2.0e-2, 0.994),    # 阶段⑩（max|Δ| 实测 8.46e-3 = 42% 门槛）
    }
    if q_type not in gates:
        raise AssertionError(f"embed_tokens 出现未预期量化类型 {q_type}（策略漂移？）")
    d_gate, cos_gate = gates[q_type]

    q = load_embed_tokens(q_gguf)
    ref = load_embed_tokens(fp16_gguf)
    assert q.shape == ref.shape, f"embed_tokens 形状不一致 {q.shape} vs {ref.shape}"
    diff = (q - ref).abs()
    row_amax = ref.abs().amax(dim=1)
    cos = torch.nn.functional.cosine_similarity(q, ref, dim=1)
    near_zero = row_amax < 1e-3  # 幅值远小于嵌入工作量级（hidden ~1e-2..30），贡献可忽略
    main = ~near_zero
    print(
        f"[PRE-Q] embed_tokens 块级（{q_type} vs fp16 输入, {tuple(q.shape)}）: "
        f"max|Δ|={float(diff.max()):.3e} mean|Δ|={float(diff.mean()):.3e} "
        f"max|Δ|/amax={float(diff.max() / max(float(row_amax.max()), 1e-30)):.3e}"
    )
    print(
        f"[PRE-Q]   row cos（幅值≥1e-3 的 {int(main.sum())} 行）: "
        f"min={float(cos[main].min()):.6f} mean={float(cos[main].mean()):.6f}; "
        f"近零行（<1e-3，d=0 无损或亚常规伪影，贡献可忽略）: {int(near_zero.sum())}/{q.shape[0]}"
    )
    assert float(diff.max()) <= d_gate, f"embed_tokens 块级 max|Δ| 超门槛: {float(diff.max()):.3e}"
    assert float(cos[main].min()) >= cos_gate, f"embed_tokens 主幅值行 cos min 超门槛: {float(cos[main].min()):.6f}"


def pearson(a: torch.Tensor, b: torch.Tensor) -> float:
    x = a.flatten().double()
    y = b.flatten().double()
    return float(torch.corrcoef(torch.stack([x, y]))[0, 1])


def cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    x = a.flatten().double()
    y = b.flatten().double()
    return float(torch.nn.functional.cosine_similarity(x, y, dim=0))


def grid_flips(mine: torch.Tensor, ref: torch.Tensor) -> tuple[int, int]:
    """FSQ 后张量的格点翻转计数：|Δ| > 半格（1/18）视为翻转了一格。"""
    d = (mine - ref).abs()
    return int((d > FSQ_HALF).sum()), d.numel()


def real_input_track(
    mine: PromptPrefill,
    fp16_path: Path,
    mock_path: Path,
    config: LmConfig,
    device: str,
    report_only: bool = False,
) -> None:
    """主验收轨：真实录制输入上 q4_0 产物 vs fp16 输入模型（同代码隔离量化噪声）。

    report_only=True 时为诊断口径：逐项打印 OK/FAIL 但不硬断言（结构断言
    与 fp16 基线自对照不受影响），用于策略横向对比时看全部门槛画像。
    """
    if not fp16_path.exists():
        print(f"\n[PRE-Q] !! 主验收轨跳过：找不到 fp16 对照 {fp16_path}（--fp16）")
        return
    print("\n[PRE-Q] ===== 主验收轨：真实录制输入（vs fp16 输入模型，同代码隔离量化噪声） =====")
    ref_sd, _, _, _ = load_prefill_state_dict(str(fp16_path))
    ref_model = build_prefill(ref_sd, config, device)
    ref_model.setup_caches(batch_size=1, device=device)

    data = np.load(mock_path)
    kw = {
        "text_token": torch.from_numpy(data["text_token"]).long().unsqueeze(0).to(device),
        "text_mask": torch.from_numpy(data["text_mask"]).float().unsqueeze(0).to(device),
        "feat": torch.from_numpy(data["feat"]).float().unsqueeze(0).to(device),
        "feat_mask": torch.from_numpy(data["feat_mask"]).float().unsqueeze(0).to(device),
    }
    t = int(kw["text_token"].shape[1])
    print(f"[PRE-Q] 输入 {mock_path.name}: T={t} text_length={int(kw['text_mask'].sum())} "
          f"audio_length={int(kw['feat_mask'].sum())}")

    r_q = mine.forward(**kw)
    r_f = ref_model.forward(**kw)

    print(f"[PRE-Q]   {'输出':<18s}{'max|Δ|':>10s} {'参考幅值':>10s} {'相对':>9s} {'Pearson':>9s}  门槛(rel,r)")
    for name, gate in REAL_GATES.items():
        a, b = getattr(r_q, name), getattr(r_f, name)
        d = float((a - b).abs().max())
        amp = float(b.abs().max())
        rel = d / max(amp, 1e-30)
        p = pearson(a, b)
        ok = rel <= gate[0] and p >= gate[1] and d <= REAL_CATASTROPHIC_REL * amp
        flag = "OK" if ok else "FAIL"
        print(f"[PRE-Q]   {name:<18s}{d:10.3e} {amp:10.3e} {rel:9.2e} {p:9.5f}  "
              f"({gate[0]:.1e},{gate[1]:.4f}) {flag}")
        if not report_only:
            assert ok, (f"主验收轨 {name} 超门槛: max|Δ|={d:.3e}（相对 {rel:.3e}，"
                        f"≤{gate[0]:.1e}）r={p:.5f} (≥{gate[1]})")

    kv_pairs = (
        ("base_kv", mine.base.base_lm.kv_cache.kv_cache, ref_model.base.base_lm.kv_cache.kv_cache),
        ("res_kv", mine.residual.residual_lm.kv_cache.kv_cache, ref_model.residual.residual_lm.kv_cache.kv_cache),
    )
    for name, a, b in kv_pairs:
        d = float((a - b).abs().max())
        amp = float(b.abs().max())
        rel = d / max(amp, 1e-30)
        gate = REAL_KV_GATES[name]
        ok = rel <= gate and d <= REAL_CATASTROPHIC_REL * amp
        print(f"[PRE-Q]   {name:<18s}{d:10.3e} {amp:10.3e} {rel:9.2e} {'—':>9s}  ({gate:.1e},—) "
              f"{'OK' if ok else 'FAIL'}")
        if not report_only:
            assert ok, f"主验收轨 {name} 超门槛: max|Δ|={d:.3e}（相对 {rel:.3e}，≤{gate:.1e}）"

    # prefill→单步缝合（decode 实际起点，mine 口径自对照）
    gen = torch.Generator().manual_seed(1234)
    curr_embed = torch.randn(1, 1024, generator=gen).to(device)
    pos_q = mine.base.base_lm.kv_cache.step()
    pos_f = ref_model.base.base_lm.kv_cache.step()
    assert pos_q == pos_f == t, f"接缝位置不一致 {pos_q}/{pos_f}/{t}"
    o_q = mine.base.forward_step(curr_embed, torch.tensor([pos_q]))
    o_f = ref_model.base.forward_step(curr_embed, torch.tensor([pos_f]))
    r_q2 = mine.residual.forward_step(
        o_q["fsq_hidden"], curr_embed, torch.tensor([mine.residual.residual_lm.kv_cache.step()])
    )
    r_f2 = ref_model.residual.forward_step(
        o_f["fsq_hidden"], curr_embed, torch.tensor([ref_model.residual.residual_lm.kv_cache.step()])
    )
    sq_f, sq_n = grid_flips(o_q["fsq_hidden"], o_f["fsq_hidden"])
    print(f"[PRE-Q]   缝合单步（pos={t}）: fsq 格点翻转 {sq_f}/{sq_n}")
    for name, a, b in (
        ("seam_raw", o_q["raw_hidden"], o_f["raw_hidden"]),
        ("seam_fsq", o_q["fsq_hidden"], o_f["fsq_hidden"]),
        ("seam_stop", o_q["stop_logits"], o_f["stop_logits"]),
        ("seam_res", r_q2["residual_hidden"], r_f2["residual_hidden"]),
        ("seam_mu", r_q2["mu"], r_f2["mu"]),
    ):
        d = float((a - b).abs().max())
        p = pearson(a, b)
        amp = float(b.abs().max())
        rel = d / max(amp, 1e-30)
        gate = REAL_SEAM_GATES[name]
        ok = rel <= gate[0] and p >= gate[1] and d <= REAL_CATASTROPHIC_REL * amp
        flag = "OK" if ok else "FAIL"
        print(f"[PRE-Q]   {name:<18s}{d:10.3e} {amp:10.3e} "
              f"{rel:9.2e} {p:9.5f}  ({gate[0]:.1e},{gate[1]:.4f}) {flag}")
        if not report_only:
            assert ok, (f"主验收轨 {name} 超门槛: max|Δ|={d:.3e}（相对 {rel:.3e}，"
                        f"≤{gate[0]:.1e}）r={p:.5f} (≥{gate[1]})")
    if report_only:
        print("[PRE-Q] [report-only] 主验收轨画像输出完毕（不作为验收结论）")
    else:
        print("[PRE-Q] 主验收轨全部门槛通过 ✔")


def mock_stress_track(mine: PromptPrefill, device: str, extend: bool) -> None:
    """压力测试轨：mock 腿 6 协议（分布外输入，信息级 + 结构硬断言）。"""
    print("\n[PRE-Q] ===== 压力测试轨：mock 腿 6（randn 分布外输入，已知混沌发散，信息级） =====")
    print("[PRE-Q] 加载原仓库 fp32 参考（MiniCPMModel(24 层,含 embed_tokens) + residual + feat_enc）…")
    orig_base, orig_fsq, orig_stop_proj, orig_stop_head, _ = build_orig_base_lm_parts(
        device=device, with_embed=True
    )
    orig_res, orig_lm_proj, orig_res_proj, max_length = build_orig_residual_lm_parts(device=device)
    orig_enc, orig_enc_proj = build_orig_feat_encoder(device=device)
    orig_base.setup_cache(1, max_length, torch.device(device), torch.float32)
    orig_res.setup_cache(1, max_length, torch.device(device), torch.float32)

    def orig_prefill(text_token, text_mask, feat, feat_mask):
        """原仓 prefill 九步（对照 voxcpm.py L794-854 逐行，同 tools.verify 腿 6）。"""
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

    cases = CASES + (EXT_CASES if extend else [])
    names = (
        "feat", "combined", "enc_raw", "enc", "lm", "res_in", "res_out", "res_h",
        "seam_raw", "seam_fsq", "seam_stop", "seam_res", "seam_mu",
    )
    worst = dict.fromkeys(names, 0.0)
    worst_pearson = dict.fromkeys(names, 1.0)
    flips = {"enc": [0, 0], "lm": [0, 0], "seam_fsq": [0, 0]}
    worst_kv = {"base": 0.0, "res": 0.0}

    for case_i, (seed, n_text, n_audio) in enumerate(cases):
        gen = torch.Generator().manual_seed(seed)
        text_ids = torch.randint(0, 73448, (n_text,), generator=gen)
        if n_audio > 0:
            feat_all = torch.randn(1, n_text + 1 + n_audio, 2, 64, generator=gen)
            feat_all[:, : n_text + 1] = 0
            prompt_feat = feat_all[0, n_text + 1:]
        else:
            prompt_feat = torch.zeros(0, 2, 64)
        inputs = build_prefill_inputs(text_ids.tolist(), prompt_feat, device=device)
        kw = {k: inputs[k] for k in ("text_token", "text_mask", "feat", "feat_mask")}

        r_mine = mine.forward(**kw)
        # 原实现 RMSNorm 有 debug print 且无 no_grad，前向期间抑制 stdout 并关梯度
        with contextlib.redirect_stdout(io.StringIO()), torch.no_grad():
            r_ref = orig_prefill(**kw)

        t = inputs["t_prefill"]
        # 结构硬断言（协议一致性，与数值精度无关）
        assert mine.t_prefill == t and mine.base.base_lm.kv_cache.current_length == t
        assert mine.residual.residual_lm.kv_cache.current_length == t
        assert (r_mine.context_patches is None) if n_audio == 0 else (r_mine.context_patches is not None)
        assert r_mine.text_length == inputs["text_length"] and r_mine.audio_length == n_audio
        assert r_mine.scale_emb == 1.0
        cond_d = float((r_mine.prefix_feat_cond - r_ref["prefix_feat_cond"]).abs().max())
        assert cond_d == 0.0, f"prefix_feat_cond 输入一致性哨兵失败: |Δ|={cond_d}"

        d_vals, p_vals = [], []
        for n, a, b in (
            ("feat", r_mine.feat_embed, r_ref["feat_embed"]),
            ("combined", r_mine.combined_embed, r_ref["combined_embed"]),
            ("enc_raw", r_mine.enc_outputs_raw, r_ref["enc_outputs_raw"]),
            ("enc", r_mine.enc_outputs, r_ref["enc_outputs"]),
            ("lm", r_mine.lm_hidden, r_ref["lm_hidden"]),
            ("res_in", r_mine.residual_inputs, r_ref["residual_inputs"]),
            ("res_out", r_mine.residual_outputs, r_ref["residual_outputs"]),
            ("res_h", r_mine.residual_hidden, r_ref["residual_hidden"]),
        ):
            d = float((a - b).abs().max())
            p = pearson(a, b)
            worst[n] = max(worst[n], d)
            worst_pearson[n] = min(worst_pearson[n], p)
            d_vals.append(f"{n}|Δ|={d:.3e}")
            p_vals.append(f"{n}r={p:.5f}")
        print(f"\n[PRE-Q] case{case_i}（seed={seed} text={n_text}+1 audio={n_audio} T={t}）")
        print(f"[PRE-Q]   prefill: {' '.join(d_vals)}")
        print(f"[PRE-Q]            {' '.join(p_vals)}")

        enc_f, enc_n = grid_flips(r_mine.enc_outputs, r_ref["enc_outputs"])
        lm_f, lm_n = grid_flips(r_mine.lm_hidden, r_ref["lm_hidden"])
        flips["enc"][0] += enc_f
        flips["enc"][1] += enc_n
        flips["lm"][0] += lm_f
        flips["lm"][1] += lm_n
        print(
            f"[PRE-Q]   fsq 格点翻转: enc {enc_f}/{enc_n} ({100.0 * enc_f / max(enc_n, 1):.2f}%)  "
            f"lm {lm_f}/{lm_n}"
        )

        kv_base_d = float((mine.base.base_lm.kv_cache.kv_cache - orig_base.kv_cache.kv_cache).abs().max())
        kv_res_d = float(
            (mine.residual.residual_lm.kv_cache.kv_cache - orig_res.kv_cache.kv_cache).abs().max()
        )
        worst_kv["base"] = max(worst_kv["base"], kv_base_d)
        worst_kv["res"] = max(worst_kv["res"], kv_res_d)
        print(f"[PRE-Q]   kv: base_kv|Δ|={kv_base_d:.3e}  res_kv|Δ|={kv_res_d:.3e}")

        # --- prefill→单步缝合检查：同一 curr_embed 续跑 1 步 ---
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

        sd_vals, sp_vals = [], []
        for n, a, b in (
            ("seam_raw", out3_mine["raw_hidden"], raw_ref),
            ("seam_fsq", out3_mine["fsq_hidden"], fsq_ref),
            ("seam_stop", out3_mine["stop_logits"], stop_ref),
            ("seam_res", mine_res_out["residual_hidden"], res_ref),
            ("seam_mu", mine_res_out["mu"], mu_ref),
        ):
            d = float((a - b).abs().max())
            p = pearson(a, b)
            worst[n] = max(worst[n], d)
            worst_pearson[n] = min(worst_pearson[n], p)
            sd_vals.append(f"{n}|Δ|={d:.3e}")
            sp_vals.append(f"{n}r={p:.5f}")
        sq_f, sq_n = grid_flips(out3_mine["fsq_hidden"], fsq_ref)
        flips["seam_fsq"][0] += sq_f
        flips["seam_fsq"][1] += sq_n
        print(f"[PRE-Q]   缝合单步: {' '.join(sd_vals)}")
        print(f"[PRE-Q]             {' '.join(sp_vals)}  fsq 翻转 {sq_f}/{sq_n}")

    print(f"\n[PRE-Q] ---- 压力测试轨汇总（{len(cases)} case，信息级不作门槛） ----")
    for k in names:
        line = f"  {k:>10}: max|Δ| = {worst[k]:.4e}"
        if k in worst_pearson:
            line += f"  min Pearson = {worst_pearson[k]:.5f}"
        print(line)
    for k, (f_, n_) in flips.items():
        print(f"  fsq 翻转 {k:>9}: {f_}/{n_} ({100.0 * f_ / max(n_, 1):.2f}%)")
    for k in ("base", "res"):
        print(f"  kv {k:>13}: max|Δ| = {worst_kv[k]:.4e}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gguf", required=True, help="量化产物 GGUF 路径（q4_0 或 fp16 基线）")
    ap.add_argument("--device", default="cpu")
    ap.add_argument(
        "--fp16",
        default=str(Path(__file__).resolve().parent.parent / "models" / "voxcpm-0.5b-unified-fp16.gguf"),
        help="主验收轨 fp16 对照模型 + embed_tokens 块级对照的输入 GGUF",
    )
    ap.add_argument(
        "--mock",
        default=str(Path(__file__).resolve().parent.parent / "assets" / "mock" / "prefill.npz"),
        help="真实录制输入（主验收轨 + 腿 6b 重放）",
    )
    ap.add_argument("--extend", action="store_true", help="压力测试轨追加 2 个长序列 mock case")
    ap.add_argument(
        "--report-only", action="store_true",
        help="诊断口径：主验收轨逐项打印 OK/FAIL 不硬断言（策略横向对比用）",
    )
    args = ap.parse_args()
    device = args.device

    # ---- 加载与结构断言 ----
    print(f"[PRE-Q] 加载并反量化 {args.gguf} …")
    sd, full_stats, subtree_stats, reader = load_prefill_state_dict(args.gguf)
    n_tensors = sum(full_stats.values())
    print(f"[PRE-Q] GGUF {n_tensors} 张量: {dict(sorted(full_stats.items()))}")
    distill_extra = count_distill_extra(t.name for t in reader.tensors)
    expect_total = 468 + distill_extra
    assert n_tensors == expect_total, (
        f"预期 {expect_total} 张量（官方 468 + 蒸馏 cfg_mlp {distill_extra}），实得 {n_tensors}"
    )
    print(f"[PRE-Q] Prefill 子树 {len(sd)} 张量: {dict(sorted(subtree_stats.items()))}")
    assert len(sd) == NUM_EXPECTED, f"预期 {NUM_EXPECTED} 个 Prefill 子树张量，实得 {len(sd)}"

    quantized = any(k in subtree_stats for k in ("Q4_0", "Q8_0") + Q4K_MLP_K_TYPES)
    if quantized:
        # 量化产物：严格核对类型直方图（embed_tokens 阶段⑩ 起 q4_0 在役产物
        # 定 Q4_K；阶段⑥ q?k_mlp 实验族为 MLP K 量化 + embed_tokens 维持
        # Q8_0 的冻结口径），防止 choose_target_type 分支放错位置而静默通过
        expect_full, expect_subtree = expected_histograms(full_stats, distill_extra)
        assert full_stats == expect_full, (
            f"全文件类型直方图 {full_stats} ≠ 预期 {expect_full}"
        )
        assert subtree_stats == expect_subtree, (
            f"子树类型直方图 {subtree_stats} ≠ 预期 {expect_subtree}"
        )
        k_type = mlp_k_type_in(full_stats)
        if k_type is not None:
            # 结构断言：K 类型只允许出现在 LM stack MLP 权重上（比计数更强，
            # 防止 attn/embed/fsq 被误降 K 量化、MLP 被误留 Q8_0 的组合错位）
            bad = [
                t.name
                for t in reader.tensors
                if t.tensor_type.name == k_type and not Q4K_MLP_NAME_PATTERN.match(t.name)
            ]
            assert not bad, f"{k_type} 出现在非 MLP 张量: {bad[:5]}"
            embed_expect = "Q8_0"
        elif full_stats.get("Q4_K") == 1:
            # 阶段⑩ --embed-q4-k 实验产物（未过主验收轨，仅实验口径识别）
            embed_expect = "Q4_K"
        else:
            # 在役策略：embed_tokens Q8_0（阶段⑩ 实测 Q4_K 未过，回退留档）
            embed_expect = "Q8_0"
        for name, expect in (
            ("base_lm.embed_tokens.weight", embed_expect),
            ("fsq_layer.in_proj.weight", "Q8_0"),
            ("base_lm.layers.0.self_attn.v_proj.weight", "Q8_0"),
        ):
            t = next(t for t in reader.tensors if t.name == name)
            assert t.tensor_type.name == expect, f"{name} 应为 {expect}，实得 {t.tensor_type.name}"
    else:
        assert full_stats == {"F16": expect_total}, f"fp16 基线直方图异常: {full_stats}"
        assert subtree_stats == {"F16": NUM_EXPECTED}
        print("[PRE-Q] 未检出量化张量，按 fp16 舍入基线口径运行")

    config = lm_config_from_gguf(reader)
    print(
        f"[PRE-Q] LmConfig（GGUF KV）: vocab_size={config.vocab_size} "
        f"audio_start_token={config.audio_start_token} scale_emb={config.scale_emb} "
        f"use_mup={config.use_mup} max_length={config.max_length}"
    )

    fp16_path = Path(args.fp16)
    mock_path = Path(args.mock)
    if quantized:
        if fp16_path.exists():
            embed_tokens_block_check(args.gguf, str(fp16_path))
        else:
            print(f"[PRE-Q] 跳过 embed_tokens 块级专项（找不到 fp16 对照 {fp16_path}）")

    # ---- 构造 PromptPrefill 并注入反量化权重 ----
    print(f"[PRE-Q] 构造 PromptPrefill 并注入反量化权重（device={device}）…")
    mine = build_prefill(sd, config, device)
    mine.setup_caches(batch_size=1, device=device)

    # ---- 主验收轨：真实录制输入（需 fp16 对照；mock 输入与权重无关无需重录） ----
    if mock_path.exists():
        real_input_track(mine, fp16_path, mock_path, config, device, report_only=args.report_only)
    else:
        print(f"\n[PRE-Q] !! 主验收轨跳过：找不到真实录制输入 {mock_path}（--mock）")

    # ---- 压力测试轨：mock 腿 6（信息级 + 结构硬断言） ----
    mock_stress_track(mine, device, args.extend)

    print(
        "\n[PRE-Q] 验收口径（2026-09-18 项目决策 + 阶段⑩）：主验收轨 = 真实录制输入 q4_0 vs fp16"
        "（门槛见 REAL_GATES/REAL_KV_GATES/REAL_SEAM_GATES，硬断言）；"
        "压力测试轨 = mock randn 分布外输入（信息级，结构断言必须通过）；"
        "embed_tokens 块级门槛按类型分档（Q8_0：max|Δ| ≤ 2e-2 且 cos ≥ 0.9999；"
        "Q4_K：max|Δ| ≤ 2e-2 且主幅值行 cos ≥ 0.994）"
    )


if __name__ == "__main__":
    main()
