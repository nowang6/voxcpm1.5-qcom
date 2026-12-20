#!/usr/bin/env python
"""L0 块级验证：量化产物全文件逐张量反量化 vs fp16 输入 GGUF（docs/quantization-qa.md §2 L0 层）。

对全文件 579 个张量（VoxCPM1.5；蒸馏版 583）逐一校验，把量化误差约束在格式理论上界内：

* 结构断言：类型直方图精确匹配（复用 validate_prefill_q4_0 的
  expected_histograms，自动识别在役 q4_0 策略 / 阶段⑥ q?k_mlp 实验族 /
  阶段⑩ embed-q4-k 实验产物）；名称-类型匹配（K 量化只允许出现在
  LM stack MLP）；两文件张量名称集合一致。
* Q8_0：逐元素 max|Δ| ≤ amax·(1/254 + 2^-11)（分块半步上界 block_amax/254
  对全局 amax 保守成立；块 scale 以 fp16 存储，舍入叠加 2^-11 项），
  另加 1% 数值余量防 fp32 反量化舍入伪影。
* Q4_0：逐元素 max|Δ| ≤ amax·(1/8 + 2^-11)（负 scale 编码 d=amax/-8 的
  固有上界 12.5%，正极端点不可表示；同样叠加 fp16 scale 舍入）。
* Q4_K/Q5_K/Q6_K（实验族，不出在役产物）：max|Δ| ≤ amax/4 纯结构健全性
  门槛（排除整行损坏/格式错误），操作面验收以 L1 主验收轨为准。
* F16/F32 保留组：与 fp16 输入逐字节一致（量化工具对保留张量为纯拷贝，
  任何差异即静默损坏）。
* 逐行 cos + 幅值分层统计（近零行 <1e-3 单列，贡献可忽略）为信息级输出。

fp16 自对照：--gguf 指向 fp16 基线时全部张量走保留组口径，应全零——
验证脚本自身正确性的前置哨兵（同 validate_prefill_q4_0 的 fp16 自对照）。

用法（在 model-export 的 .venv 下）:
    python validate_block_level.py --gguf ../models/voxcpm1.5-0.5b-distill-unified-q4_0.gguf
    python validate_block_level.py --gguf <候选产物>.gguf --report-only   # 诊断口径
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

MODEL_EXPORT_DIR = Path(__file__).resolve().parent.parent / "model-export"
sys.path.insert(0, str(MODEL_EXPORT_DIR))

import gguf
import numpy as np
import torch
from gguf import GGUFReader
from gguf.quants import dequantize

# 复用主验收脚本的结构断言口径（直方图分档 / K 量化名称模式），防止两处漂移
from validate_prefill_q4_0 import (
    EXPECT_TOTAL as EXPECTED_TOTAL,
)
from validate_prefill_q4_0 import (
    Q4K_MLP_K_TYPES,
    Q4K_MLP_NAME_PATTERN,
    checked_f16_groups,
    count_distill_extra,
    expected_histograms,
    mlp_k_type_in,
)

# 逐类型理论上界（相对张量全局 amax；分块上界对全局 amax 保守成立）+ 1% 余量。
# 注意 ggml 量化类型的块 scale d 以 fp16 存储，d 的舍入（相对误差 ≤ 2^-11）
# 叠加到反量化结果上，故上界 = 量化步长项 + 2^-11 项：
#   err ≤ amax_block·step_bound·(1+2^-11) + amax_block·2^-11
MARGIN = 1.01
FP16_SCALE_ERR = 2.0 ** -11
REL_GATES = {
    # 分块 step=block_amax/127，半步上界 1/254 + fp16 scale 舍入
    "Q8_0": (1.0 / 254.0 + FP16_SCALE_ERR) * MARGIN,
    # 负 scale 编码 d=amax/-8 的固有上界 12.5%（正极端点不可表示）+ fp16 scale 舍入
    "Q4_0": (1.0 / 8.0 + FP16_SCALE_ERR) * MARGIN,
    # 实验族：纯结构健全性（见 docstring），操作面验收以 L1 主验收轨为准
    "Q4_K": 1.0 / 4.0,
    "Q5_K": 1.0 / 4.0,
    "Q6_K": 1.0 / 4.0,
}
NEAR_ZERO_ROW_AMAX = 1e-3  # 近零行阈值（与 embed_tokens 块级专项同口径）


def load_tensors(reader: GGUFReader) -> dict[str, tuple[np.ndarray, str]]:
    """读取 GGUF 全部张量 → {name: (data, type_name)}（data 为原始存储视图）。"""
    return {t.name: (t.data, t.tensor_type.name) for t in reader.tensors}


def dequant_fp32(data: np.ndarray, type_name: str) -> torch.Tensor:
    """反量化为 fp32 torch 张量；F16/F32 直接转（gguf.quants.dequantize 只接受量化类型）。"""
    arr = dequantize(data, gguf.GGMLQuantizationType[type_name]) if type_name not in ("F16", "F32") else data
    return torch.from_numpy(np.ascontiguousarray(arr)).float()


def row_cos_stats(q: torch.Tensor, ref: torch.Tensor) -> tuple[float, float, int, int]:
    """逐行 cos（2D 展开），按参考行幅值分层。返回 (主幅值行 min, 主幅值行 mean, 主行数, 近零行数)。"""
    q2 = q.reshape(-1, q.shape[-1]).double()
    r2 = ref.reshape(-1, ref.shape[-1]).double()
    row_amax = r2.abs().amax(dim=1)
    main = row_amax >= NEAR_ZERO_ROW_AMAX
    if not bool(main.any()):
        return float("nan"), float("nan"), 0, int((~main).sum())
    cos = torch.nn.functional.cosine_similarity(q2[main], r2[main], dim=1)
    return float(cos.min()), float(cos.mean()), int(main.sum()), int((~main).sum())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gguf", required=True, help="量化产物 GGUF 路径（或 fp16 基线自对照）")
    ap.add_argument(
        "--fp16",
        default=str(Path(__file__).resolve().parent.parent / "models" / "voxcpm1.5-0.5b-distill-unified-fp16.gguf"),
        help="fp16 输入 GGUF（反量化对照基准）",
    )
    ap.add_argument("--report-only", action="store_true",
                    help="诊断口径：逐项打印 OK/FAIL 不硬断言（策略横向对比用）")
    ap.add_argument("--verbose", action="store_true", help="打印每个量化张量的逐行 cos 明细")
    args = ap.parse_args()

    print(f"[L0] 加载产物 {args.gguf}")
    reader = GGUFReader(args.gguf)
    quant = load_tensors(reader)
    print(f"[L0] 加载 fp16 基准 {args.fp16}")
    ref = load_tensors(GGUFReader(args.fp16))

    # ---- 结构断言：名称集合 + 类型直方图 ----
    assert set(quant) == set(ref), (
        f"张量名称集合不一致：仅产物有 {sorted(set(quant) - set(ref))[:5]}，"
        f"仅基准有 {sorted(set(ref) - set(quant))[:5]}"
    )
    # 蒸馏 cfg_mlp 一致性由上面的名称集合断言保证（产物/基准必须成对出现）
    distill_extra = count_distill_extra(quant)
    assert len(quant) == EXPECTED_TOTAL + distill_extra, (
        f"预期 {EXPECTED_TOTAL + distill_extra} 张量（官方 {EXPECTED_TOTAL} + 蒸馏 cfg_mlp {distill_extra}），"
        f"实得 {len(quant)}"
    )

    full_stats: dict[str, int] = {}
    for _, type_name in quant.values():
        full_stats[type_name] = full_stats.get(type_name, 0) + 1
    print(f"[L0] 全文件 {len(quant)} 张量: {dict(sorted(full_stats.items()))}")

    quantized = any(t in full_stats for t in ("Q4_0", "Q8_0") + Q4K_MLP_K_TYPES)
    if quantized:
        expect_full, _ = expected_histograms(full_stats, distill_extra, checked_f16_groups(reader))
        assert full_stats == expect_full, f"全文件类型直方图 {full_stats} ≠ 预期 {expect_full}"
        k_type = mlp_k_type_in(full_stats)
        if k_type is not None:
            bad = [n for n, (_, t) in quant.items()
                   if t == k_type and not Q4K_MLP_NAME_PATTERN.match(n)]
            assert not bad, f"{k_type} 出现在非 MLP 张量: {bad[:5]}"
    else:
        assert full_stats == {"F16": EXPECTED_TOTAL + distill_extra}, f"fp16 基线直方图异常: {full_stats}"
        print("[L0] 未检出量化张量，按 fp16 自对照口径运行（全部应逐字节一致）")

    # ---- 逐张量校验 ----
    failures: list[str] = []
    # 每类型汇总：count / 最差 max|Δ|/amax / 最差张量
    summary: dict[str, list] = {}
    n_preserved = 0
    for name in sorted(quant):
        q_data, q_type = quant[name]
        r_data, r_type = ref[name]
        assert r_type == "F16", f"fp16 基准出现非 F16 张量 {name}: {r_type}"

        if q_type not in REL_GATES:
            # 保留组：数据逐字节一致。形状元数据允许尾部单例维差异（ggml 重写
            # GGUF 时折叠 trailing 1-dims，如 feat_encoder.special_token
            # [1,1,1,1024] → [1024]，数据不变）。
            ok = q_type == r_type and q_data.size == r_data.size and \
                q_data.nbytes == r_data.nbytes and q_data.tobytes() == r_data.tobytes()
            n_preserved += 1
            if not ok:
                failures.append(f"{name}: 保留组 {q_type} 与 fp16 输入非逐字节一致")
                print(f"[L0]   FAIL {name}: 保留组 {q_type} 数据与 fp16 输入不一致")
            continue

        q = dequant_fp32(q_data, q_type)
        r = dequant_fp32(r_data, r_type)
        if q.shape != r.shape:
            # 量化允许布局折叠（audio_vae 卷积核 3D→2D）：元素数一致即可，
            # 逐元素序由折叠契约保证（quantize.cpp choose_output_layout）
            assert q.numel() == r.numel(), f"{name}: 元素数不一致 {q.shape} vs {r.shape}"
            q, r = q.reshape(-1), r.reshape(-1)
        diff = (q - r).abs()
        amax = float(r.abs().max())
        max_d = float(diff.max()) if diff.numel() else 0.0
        rel = max_d / max(amax, 1e-30)
        gate = REL_GATES[q_type]
        ok = rel <= gate

        q2 = q.reshape(-1, q.shape[-1]) if q.ndim > 1 else q.reshape(1, -1)
        r2 = r.reshape(-1, r.shape[-1]) if r.ndim > 1 else r.reshape(1, -1)
        cos_min, cos_mean, n_main, n_near0 = row_cos_stats(q2, r2)
        entry = summary.setdefault(q_type, [0, 0.0, ""])
        entry[0] += 1
        if rel > entry[1]:
            entry[1], entry[2] = rel, name

        flag = "OK" if ok else "FAIL"
        if args.verbose or not ok:
            print(f"[L0]   {flag} {name} ({q_type} {tuple(q_data.shape)}): "
                  f"max|Δ|={max_d:.3e} amax={amax:.3e} rel={rel:.3e} (≤{gate:.3e}) "
                  f"row_cos[主幅值 {n_main} 行] min={cos_min:.6f} mean={cos_mean:.6f} "
                  f"近零行 {n_near0}")
        if not ok:
            failures.append(f"{name}: {q_type} rel={rel:.3e} 超上界 {gate:.3e}")

    # ---- 汇总 ----
    print(
        f"\n[L0] ========== 汇总（{len(quant)} 张量：量化 {len(quant) - n_preserved} "
        f"+ 保留 {n_preserved}） ==========")
    for type_name in sorted(summary):
        count, worst_rel, worst_name = summary[type_name]
        print(f"[L0]   {type_name}: {count} 张量, 最差 rel=max|Δ|/amax={worst_rel:.3e} "
              f"(上界 {REL_GATES[type_name]:.3e}) @ {worst_name}")
    print(f"[L0]   保留组（F16 逐字节一致）: {n_preserved} 张量")

    if failures:
        print(f"\n[L0] {len(failures)} 项超差:")
        for f in failures[:20]:
            print(f"[L0]   {f}")
        if not args.report_only:
            raise AssertionError(f"L0 块级校验失败：{len(failures)} 项超差（--report-only 可看全画像）")
        print("[L0] [report-only] 画像输出完毕（不作为验收结论）")
    else:
        print("\n[L0] 全部门槛通过 ✔")


if __name__ == "__main__":
    main()
