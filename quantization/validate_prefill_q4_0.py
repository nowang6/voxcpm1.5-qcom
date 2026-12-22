#!/usr/bin/env python
"""VoxCPM1.5 Prompt Prefill 量化验证。

以同源 FP16 为对照，在 assets/mock/prefill.npz 上核对八个中间量、双 KV 和首步衔接。
词嵌入另做逐行反量化检查。随机输入仅用于压力测试，保留结构断言。

用法（在 model-export 的 .venv 下）:
    python ../quantization/validate_prefill_q4_0.py \
        --gguf ../models/voxcpm1.5-0.5b-cfg-k12_single_v1-q4_0.gguf
    # fp16 舍入基线（主验收轨自对照，应全零）：
    python ../quantization/validate_prefill_q4_0.py \
        --gguf ../models/voxcpm1.5-0.5b-cfg-k12_single_v1-fp16.gguf
"""
from __future__ import annotations

import argparse
import contextlib
import io
import math
import sys
from pathlib import Path

MODEL_EXPORT_DIR = Path(__file__).resolve().parent.parent / "model-export"
sys.path.insert(0, str(MODEL_EXPORT_DIR))

import numpy as np
import torch
from dit import DitConfig
from feat import EncConfig, FeatureEncoderStep
from gguf import GGUFReader
from gguf.quants import dequantize
from lm import BaseLMStep, LmConfig, PromptPrefill, ResidualLMStep, build_prefill_inputs
from tools.common import DEFAULT_GGUF_CFG
from tools.verify import (
    build_orig_base_lm_parts,
    build_orig_feat_encoder,
    build_orig_residual_lm_parts,
)

BASE_PREFIXES = ("base_lm.", "fsq_layer.", "stop_proj.", "stop_head.")
RES_PREFIXES = ("residual_lm.", "lm_to_dit_proj.", "res_to_dit_proj.")
ENC_PREFIXES = ("feat_encoder.", "enc_to_lm_proj.")

NUM_BASE, NUM_RES, NUM_ENC = 225, 77, 78  # base 含 embed_tokens（224 + 1）；1.5：residual 8 层、feat 8 层
NUM_EXPECTED = NUM_BASE + NUM_RES + NUM_ENC  # 380

PATCH_SIZE = DitConfig().patch_size  # VoxCPM1.5 patch_size（压力轨 mock 的 latent patch 维）
FSQ_GRID = 1.0 / 9.0   # 0.1111，格点翻转判定阈值的一半为 1/18
FSQ_HALF = FSQ_GRID / 2.0

# 结构常量（VoxCPM1.5，与 tools/export_gguf.EXPECTED_TOTAL 一致；蒸馏版 dit.cfg_mlp +4 全为 F16）。
# 由 quantize.cpp 规则逐张量推算并经 --dry-run 证实：
#   Q4_0 16 = audio_vae 普通卷积（model.1 + 5 块 × 3 个 k=1 卷积）
#   Q8_0 313 = prefill 子树 287 + audio_vae 转置卷积 5（model.2～6）+ dit SwiGLU layers 1..7 共 21
#   F16 250 = prefill 子树 93 + audio_vae 91（depthwise 16 + bias/alpha 75）+ dit 其余 66
EXPECT_TOTAL = 579
N_Q4_0, N_Q8_0, N_F16 = 16, 313, 250
N_SUB_Q8_0, N_SUB_F16 = 287, 93
EXPECT_FULL_HISTOGRAM = {"Q4_0": N_Q4_0, "Q8_0": N_Q8_0, "F16": N_F16}
# 380 张量子树：Q8_0 287 = base 组 171（base_lm 168 + embed_tokens 1 + fsq 2）
#   + residual 组 58（residual_lm 56 + dit_proj 2）+ feat 组 58（layers 56 + in_proj/enc_to_lm_proj 2）；
#   F16 93 = base 组 54（norm 49 + fsq bias 2 + stop 3）+ residual 组 19 + feat 组 20
EXPECT_SUBTREE_HISTOGRAM = {"Q8_0": N_SUB_Q8_0, "F16": N_SUB_F16}

# CFG 蒸馏版 DiT 带 cfg_mlp 4 张量（F16 透传，全文件 579 → 583）；半套（1–3 张量）
# 是导出/量化事故，与推理侧 unified-cfm 的 use_distill ⟺ cfg_mlp 4 键校验同构
DISTILL_NAME_PREFIX = "dit.cfg_mlp."


def count_distill_extra(names) -> int:
    """统计 dit.cfg_mlp.* 张量数（0=官方口径，4=CFG 蒸馏口径），半套即断言。"""
    n = sum(1 for name in names if name.startswith(DISTILL_NAME_PREFIX))
    assert n in (0, 4), f"dit.cfg_mlp.* 仅 {n}/4 张量，半套是导出/量化事故"
    return n


# 独立于量化器，从声明展开受保护的 Q8_0 矩阵，同时用于类型和直方图验收。
ATTENTION = ("self_attn.q", "self_attn.k", "self_attn.v", "self_attn.o")
MLP = ("mlp.gate", "mlp.up", "mlp.down")


def build_f16_groups() -> dict[str, set[str]]:
    groups = {
        "dit": {f"dit.decoder.layers.{i}.{p}_proj.weight" for i in range(1, 8) for p in MLP},
        "fsq": {"fsq_layer.in_proj.weight", "fsq_layer.out_proj.weight"},
        "enc-proj": {"enc_to_lm_proj.weight"},
    }
    for layer in range(24):
        groups[f"base-{layer}"] = set()
        for projection in ATTENTION + MLP:
            matrix = f"base_lm.layers.{layer}.{projection}_proj.weight"
            groups[f"base-{layer}"].add(matrix)
            groups[f"base-{layer}-{projection.split('.')[1]}"] = {matrix}
    return groups


F16_GROUPS = build_f16_groups()


def selected_matrices(groups) -> set[str]:
    selected = set()
    for group in groups:
        weights = F16_GROUPS.get(group)
        if not weights or selected.intersection(weights):
            raise ValueError(f"无效的 quantize.keep_f16: {groups}")
        selected.update(weights)
    return selected


def checked_f16_groups(reader: GGUFReader) -> set[str]:
    """只认可显式声明的实验。按模型结构逐张量核对，不能由候选直方图反推策略。"""
    field = reader.fields.get("quantize.keep_f16")
    if field is None:
        return set()
    names = field.contents().split(",")
    selected = selected_matrices(names)
    groups = set(names)
    types = {t.name: t.tensor_type.name for t in reader.tensors}
    for key in sorted(set().union(*F16_GROUPS.values())):
        expected = "F16" if key in selected else "Q8_0"
        if types.get(key) != expected:
            raise ValueError(f"{key} 应为 {expected}，实得 {types.get(key)}")
    if "dit" in groups and any(v != "F16" for k, v in types.items() if k.startswith("dit.")):
        raise ValueError("DiT 全 F16 实验中仍存在其他精度")
    print(f"[QA] quantize.keep_f16={field.contents()}")
    return groups


def expected_histograms(
    distill_extra: int = 0, groups: set[str] | None = None
) -> tuple[dict[str, int], dict[str, int]]:
    f16 = N_F16 + distill_extra
    if groups:
        selected = selected_matrices(groups)
        sub = len(selected - F16_GROUPS["dit"])
        total = len(selected)
        return (
            {"Q4_0": N_Q4_0, "Q8_0": N_Q8_0 - total, "F16": f16 + total},
            {"Q8_0": N_SUB_Q8_0 - sub, "F16": N_SUB_F16 + sub},
        )
    return {**EXPECT_FULL_HISTOGRAM, "F16": f16}, EXPECT_SUBTREE_HISTOGRAM

CASES = [(0, 17, 7), (1, 6, 0)]        # tools.verify 腿 6 协议，seed 生成顺序逐行一致
EXT_CASES = [(2, 33, 15), (3, 9, 0)]   # --extend：长序列统计误差随 T 叠加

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
#
# VoxCPM1.5 沿用原相对门槛。两项已知超差见 quantization/README.md 的验收快照。
REAL_GATES = {
    "feat_embed": (4.9e-3, 0.9999),        # 1.0e-2 ÷ 2.042
    "combined_embed": (4.9e-3, 0.9999),
    "enc_outputs_raw": (1.54e-2, 0.9998),  # 3.0    ÷ 194.7（≈1.5%）
    "enc_outputs": (1.54e-2, 0.9998),
    "lm_hidden": (1.91e-2, 0.999),
    "residual_inputs": (1.54e-2, 0.9998),
    "residual_outputs": (6.4e-3, 0.9998),  # 3.0e-1 ÷ 46.98
    "residual_hidden": (3.7e-3, 0.9998),   # 8.0e-2 ÷ 21.39
}
REAL_KV_GATES = {"base_kv": 1.05e-2, "res_kv": 1.6e-2}  # 0.15÷14.2、0.2÷12.5
REAL_SEAM_GATES = {
    "seam_raw": (1.37e-2, 0.998),          # 5.0e-2 ÷ 3.651
    "seam_fsq": (2.05e-2, 0.998),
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


def read_config(reader: GGUFReader, section: str, config_type):
    """导出器会写出全部配置字段。缺键或损坏时禁止混用类默认值。"""
    values = {}
    for name in config_type.model_fields:
        key = f"voxcpm_{section}_config_{name}"
        if key not in reader.fields:
            raise ValueError(f"GGUF 缺少配置 {key}")
        values[name] = reader.fields[key].contents()
    return config_type.model_validate(values)


def lm_config_from_gguf(reader: GGUFReader) -> LmConfig:
    return read_config(reader, "lm", LmConfig)


def enc_config_from_gguf(reader: GGUFReader) -> EncConfig:
    return read_config(reader, "enc", EncConfig)


def build_prefill(
    sd: dict[str, torch.Tensor], config: LmConfig, device: str, enc_config: EncConfig | None = None
) -> PromptPrefill:
    """按前缀分三组注入 BaseLMStep / ResidualLMStep / FeatureEncoderStep 并装配。"""
    base_sd = {k: v for k, v in sd.items() if k.startswith(BASE_PREFIXES)}
    res_sd = {k: v for k, v in sd.items() if k.startswith(RES_PREFIXES)}
    enc_sd = {k: v for k, v in sd.items() if k.startswith(ENC_PREFIXES)}
    assert len(base_sd) == NUM_BASE, f"base 组预期 {NUM_BASE}，实得 {len(base_sd)}"
    assert len(res_sd) == NUM_RES, f"residual 组预期 {NUM_RES}，实得 {len(res_sd)}"
    assert len(enc_sd) == NUM_ENC, f"feat 组预期 {NUM_ENC}，实得 {len(enc_sd)}"

    base = BaseLMStep(config)
    base.load_state_dict(base_sd, strict=True)
    residual = ResidualLMStep(config)
    residual.load_state_dict(res_sd, strict=True)
    feat = FeatureEncoderStep(enc_config or EncConfig())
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
    """逐行对比词嵌入与 FP16 基准，单独统计余弦相似度易失真的近零行。"""
    reader = GGUFReader(q_gguf)
    t = next(t for t in reader.tensors if t.name == "base_lm.embed_tokens.weight")
    q_type = t.tensor_type.name
    if q_type != "Q8_0":
        raise AssertionError(f"embed_tokens 出现未预期量化类型 {q_type}（策略漂移？）")
    d_gate, cos_gate = 2.0e-2, 0.9999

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


def exact_flips(mine: torch.Tensor, ref: torch.Tensor) -> tuple[int, int]:
    """离散潜变量（仍在 FSQ 格点上）的翻转计数：逐元素精确不等，不设阈值。"""
    return int((mine != ref).sum()), ref.numel()


def rel_error(d: float, amp: float) -> float:
    """相对误差 = max|Δ| / max(参考幅值, 1e-30)（零幅值参考不除零，d>0 时 rel 巨大即判超差）。"""
    return d / max(amp, 1e-30)


def gate_verdict(d: float, amp: float, rel_gate: float, p: float | None = None,
                 p_gate: float | None = None) -> tuple[float, bool]:
    """单项门槛判定 → (rel, ok)：相对误差 ≤ rel_gate 且 max|Δ| ≤ 10% 参考幅值（灾难护栏）；
    给出 Pearson 下限时还须 p ≥ p_gate（KV 用独立判据，不传 p/p_gate）。边界均为闭区间。"""
    if not math.isfinite(d) or not math.isfinite(amp) or (p is not None and not math.isfinite(p)):
        return math.inf, False
    rel = rel_error(d, amp)
    ok = rel <= rel_gate and d <= REAL_CATASTROPHIC_REL * amp
    if p_gate is not None:
        ok = ok and p is not None and p >= p_gate
    return rel, ok


def real_input_track(
    mine: PromptPrefill,
    fp16_path: Path,
    mock_path: Path,
    config: LmConfig,
    enc_config: EncConfig,
    device: str,
    report_only: bool = False,
) -> None:
    """主验收轨：真实录制输入上 q4_0 产物 vs fp16 输入模型（同代码隔离量化噪声）。

    report_only=True 时为诊断口径：逐项打印 OK/FAIL 但不硬断言（结构断言
    与 fp16 基线自对照不受影响），用于策略横向对比时看全部门槛画像。
    """
    print("\n[PRE-Q] ===== 主验收轨：真实录制输入（vs fp16 输入模型，同代码隔离量化噪声） =====")
    ref_sd, _, _, ref_reader = load_prefill_state_dict(str(fp16_path))
    if lm_config_from_gguf(ref_reader) != config or enc_config_from_gguf(ref_reader) != enc_config:
        raise ValueError("候选与 FP16 的 LM 或 FeatEncoder 配置不一致")
    ref_model = build_prefill(ref_sd, config, device, enc_config)
    del ref_sd, ref_reader
    ref_model.setup_caches(batch_size=1, device=device)

    data = np.load(mock_path)
    kw = {
        "text_token": torch.from_numpy(data["text_token"]).long().unsqueeze(0).to(device),
        "text_mask": torch.from_numpy(data["text_mask"]).float().unsqueeze(0).to(device),
        "feat": torch.from_numpy(data["feat"]).float().unsqueeze(0).to(device),
        "feat_mask": torch.from_numpy(data["feat_mask"]).float().unsqueeze(0).to(device),
    }
    t = int(kw["text_token"].shape[1])
    if kw["feat"].shape != (1, t, PATCH_SIZE, enc_config.in_dim):
        raise ValueError(f"{mock_path}: feat 形状与 GGUF 配置不符")
    print(f"[PRE-Q] 输入 {mock_path.name}: T={t} text_length={int(kw['text_mask'].sum())} "
          f"audio_length={int(kw['feat_mask'].sum())}")

    # out_proj 的输入是离散后的潜变量，输出投影的 1024 个通道已不在格点上。
    cells = []

    def capture_cells(_module, inputs):
        z = inputs[0]
        cells.append(z.reshape(-1, z.shape[-1])[-1].detach().clone())

    with mine.base.fsq_layer.out_proj.register_forward_pre_hook(capture_cells), \
            ref_model.base.fsq_layer.out_proj.register_forward_pre_hook(capture_cells):
        r_q = mine.forward(**kw)
        r_f = ref_model.forward(**kw)

    print(f"[PRE-Q]   {'输出':<18s}{'max|Δ|':>10s} {'参考幅值':>10s} {'相对':>9s} {'Pearson':>9s}  门槛(rel,r)")
    failures = []
    for name, gate in REAL_GATES.items():
        a, b = getattr(r_q, name), getattr(r_f, name)
        d = float((a - b).abs().max())
        amp = float(b.abs().max())
        p = pearson(a, b)
        rel, ok = gate_verdict(d, amp, gate[0], p, gate[1])
        flag = "OK" if ok else "FAIL"
        print(f"[PRE-Q]   {name:<18s}{d:10.3e} {amp:10.3e} {rel:9.2e} {p:9.5f}  "
              f"({gate[0]:.2e},{gate[1]:.4f}) {flag}")
        if not ok:
            failures.append(name)

    kv_pairs = (
        ("base_kv", mine.base.base_lm.kv_cache.kv_cache, ref_model.base.base_lm.kv_cache.kv_cache),
        ("res_kv", mine.residual.residual_lm.kv_cache.kv_cache, ref_model.residual.residual_lm.kv_cache.kv_cache),
    )
    for name, a, b in kv_pairs:
        d = float((a - b).abs().max())
        amp = float(b.abs().max())
        gate = REAL_KV_GATES[name]
        rel, ok = gate_verdict(d, amp, gate)
        print(f"[PRE-Q]   {name:<18s}{d:10.3e} {amp:10.3e} {rel:9.2e} {'—':>9s}  ({gate:.2e},—) "
              f"{'OK' if ok else 'FAIL'}")
        if not ok:
            failures.append(name)

    # prefill→单步缝合（decode 实际起点，mine 口径自对照）
    gen = torch.Generator().manual_seed(1234)
    curr_embed = torch.randn(1, 1024, generator=gen).to(device)
    pos_q = mine.base.base_lm.kv_cache.step()
    pos_f = ref_model.base.base_lm.kv_cache.step()
    assert pos_q == pos_f == t, f"接缝位置不一致 {pos_q}/{pos_f}/{t}"
    with mine.base.fsq_layer.out_proj.register_forward_pre_hook(capture_cells), \
            ref_model.base.fsq_layer.out_proj.register_forward_pre_hook(capture_cells):
        o_q = mine.base.forward_step(curr_embed, torch.tensor([pos_q]))
        o_f = ref_model.base.forward_step(curr_embed, torch.tensor([pos_f]))
    last_q, last_f, step_q, step_f = cells
    last_flips, last_total = exact_flips(last_q, last_f)
    step_flips, step_total = exact_flips(step_q, step_f)
    print(f"[PRE-Q]   FSQ 潜变量格点翻转: 末位 {last_flips}/{last_total} 首步 {step_flips}/{step_total}")
    r_q2 = mine.residual.forward_step(
        o_q["fsq_hidden"], curr_embed, torch.tensor([mine.residual.residual_lm.kv_cache.step()])
    )
    r_f2 = ref_model.residual.forward_step(
        o_f["fsq_hidden"], curr_embed, torch.tensor([ref_model.residual.residual_lm.kv_cache.step()])
    )
    sq_f, sq_n = grid_flips(o_q["fsq_hidden"], o_f["fsq_hidden"])
    print(f"[PRE-Q]   缝合单步（pos={t}）: FSQ 输出投影后差值超过半格 {sq_f}/{sq_n}")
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
        gate = REAL_SEAM_GATES[name]
        rel, ok = gate_verdict(d, amp, gate[0], p, gate[1])
        flag = "OK" if ok else "FAIL"
        print(f"[PRE-Q]   {name:<18s}{d:10.3e} {amp:10.3e} "
              f"{rel:9.2e} {p:9.5f}  ({gate[0]:.2e},{gate[1]:.4f}) {flag}")
        if not ok:
            failures.append(name)
    if report_only:
        print("[PRE-Q] [report-only] 主验收轨画像输出完毕（不作为验收结论）")
    elif failures:
        raise SystemExit(f"主验收轨超门槛：{', '.join(failures)}")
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
        """原仓 prefill 九步（同 tools.verify 的 prefill 检查）。"""
        feat_embed = orig_enc(feat)
        feat_embed = orig_enc_proj(feat_embed)
        scale_emb = 1.0  # use_mup=False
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
            feat_all = torch.randn(1, n_text + 1 + n_audio, PATCH_SIZE, 64, generator=gen)
            feat_all[:, : n_text + 1] = 0
            prompt_feat = feat_all[0, n_text + 1:]
        else:
            prompt_feat = torch.zeros(0, PATCH_SIZE, 64)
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
        default=str(DEFAULT_GGUF_CFG),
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
    fp16_path = Path(args.fp16)
    mock_path = Path(args.mock)
    for path in (fp16_path, mock_path):
        if not path.is_file():
            ap.error(f"主验收轨缺少文件 {path}")

    # ---- 加载与结构断言 ----
    print(f"[PRE-Q] 加载并反量化 {args.gguf} …")
    sd, full_stats, subtree_stats, reader = load_prefill_state_dict(args.gguf)
    n_tensors = sum(full_stats.values())
    print(f"[PRE-Q] GGUF {n_tensors} 张量: {dict(sorted(full_stats.items()))}")
    distill_extra = count_distill_extra(t.name for t in reader.tensors)
    expect_total = EXPECT_TOTAL + distill_extra
    assert n_tensors == expect_total, (
        f"预期 {expect_total} 张量（官方 {EXPECT_TOTAL} + 蒸馏 cfg_mlp {distill_extra}），实得 {n_tensors}"
    )
    print(f"[PRE-Q] Prefill 子树 {len(sd)} 张量: {dict(sorted(subtree_stats.items()))}")
    assert len(sd) == NUM_EXPECTED, f"预期 {NUM_EXPECTED} 个 Prefill 子树张量，实得 {len(sd)}"

    quantized = any(k in subtree_stats for k in ("Q4_0", "Q8_0"))
    if quantized:
        groups = checked_f16_groups(reader)
        expect_full, expect_subtree = expected_histograms(distill_extra, groups)
        assert full_stats == expect_full, (
            f"全文件类型直方图 {full_stats} ≠ 预期 {expect_full}"
        )
        assert subtree_stats == expect_subtree, (
            f"子树类型直方图 {subtree_stats} ≠ 预期 {expect_subtree}"
        )
        for name, expect in (
            ("base_lm.embed_tokens.weight", "Q8_0"),
            ("fsq_layer.in_proj.weight", "F16" if "fsq" in groups else "Q8_0"),
            ("base_lm.layers.0.self_attn.v_proj.weight", "F16" if {"base-0", "base-0-v"} & groups else "Q8_0"),
        ):
            t = next(t for t in reader.tensors if t.name == name)
            assert t.tensor_type.name == expect, f"{name} 应为 {expect}，实得 {t.tensor_type.name}"
    else:
        assert full_stats == {"F16": expect_total}, f"fp16 基线直方图异常: {full_stats}"
        assert subtree_stats == {"F16": NUM_EXPECTED}
        print("[PRE-Q] 未检出量化张量，按 fp16 舍入基线口径运行")

    if reader.fields["voxcpm_dit_config_patch_size"].contents() != PATCH_SIZE:
        raise ValueError(f"GGUF patch_size 与 VoxCPM1.5 不符，预期 {PATCH_SIZE}")
    config = lm_config_from_gguf(reader)
    enc_config = enc_config_from_gguf(reader)
    print(
        f"[PRE-Q] LmConfig（GGUF KV）: vocab_size={config.vocab_size} "
        f"audio_start_token={config.audio_start_token} scale_emb={config.scale_emb} "
        f"use_mup={config.use_mup} max_length={config.max_length}"
    )

    if quantized:
        embed_tokens_block_check(args.gguf, str(fp16_path))

    # ---- 构造 PromptPrefill 并注入反量化权重 ----
    print(f"[PRE-Q] 构造 PromptPrefill 并注入反量化权重（device={device}）…")
    mine = build_prefill(sd, config, device, enc_config)
    del sd, reader
    mine.setup_caches(batch_size=1, device=device)

    # ---- 主验收轨：真实录制输入（需 fp16 对照；mock 输入与权重无关无需重录） ----
    real_input_track(mine, fp16_path, mock_path, config, enc_config, device, report_only=args.report_only)

    # ---- 压力测试轨：mock 腿 6（信息级 + 结构硬断言） ----
    mock_stress_track(mine, device, args.extend)

    print(
        "\n[PRE-Q] 验收口径：主验收轨 = 真实录制输入 q4_0 vs fp16"
        "（门槛见 REAL_GATES/REAL_KV_GATES/REAL_SEAM_GATES，硬断言）；"
        "压力测试轨 = mock randn 分布外输入（信息级，结构断言必须通过）；"
        "embed_tokens Q8_0 块级门槛为 max|Δ| ≤ 2e-2 且主幅值行 cos ≥ 0.9999"
    )


if __name__ == "__main__":
    main()
