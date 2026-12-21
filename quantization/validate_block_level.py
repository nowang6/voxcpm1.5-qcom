#!/usr/bin/env python
"""L0 块级验证：量化产物全文件逐张量反量化 vs fp16 输入 GGUF（docs/quantization-qa.md §2 L0 层）。

对全文件 579 个张量（VoxCPM1.5；蒸馏版 583）逐一校验，把量化误差约束在格式理论上界内：

* 按默认策略和声明的 F16 分组检查类型直方图，核对两个文件的张量名称集合。
* Q8_0：逐元素 max|Δ| ≤ amax·(1/254 + 2^-11)（分块半步上界 block_amax/254
  对全局 amax 保守成立；块 scale 以 fp16 存储，舍入叠加 2^-11 项），
  另加 1% 数值余量防 fp32 反量化舍入伪影。
* Q4_0：逐元素 max|Δ| ≤ amax·(1/8 + 2^-11)（负 scale 编码 d=amax/-8 的
  固有上界 12.5%，正极端点不可表示；同样叠加 fp16 scale 舍入）。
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

# 与主验收脚本共用直方图规则。
from validate_prefill_q4_0 import (
    EXPECT_TOTAL as EXPECTED_TOTAL,
)
from validate_prefill_q4_0 import (
    checked_f16_groups,
    count_distill_extra,
    expected_histograms,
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


def check_name_sets(quant: dict, ref: dict) -> None:
    """两文件张量名称集合必须一致（结构硬断言，--report-only 亦不豁免）。"""
    assert set(quant) == set(ref), (
        f"张量名称集合不一致：仅产物有 {sorted(set(quant) - set(ref))[:5]}，"
        f"仅基准有 {sorted(set(ref) - set(quant))[:5]}"
    )


def preserved_bytes_identical(q_type: str, r_type: str, q_data: np.ndarray, r_data: np.ndarray) -> bool:
    """保留组逐字节一致：类型、元素数、字节数与字节全部相同。形状元数据允许尾部单例维差异
    （ggml 重写 GGUF 时折叠 trailing 1-dims，如 feat_encoder.special_token [1,1,1,1024] → [1024]，数据不变）。"""
    return q_type == r_type and q_data.size == r_data.size and \
        q_data.nbytes == r_data.nbytes and q_data.tobytes() == r_data.tobytes()


def align_folded_shapes(q: torch.Tensor, r: torch.Tensor, name: str) -> tuple[torch.Tensor, torch.Tensor]:
    """量化允许布局折叠（audio_vae 卷积核 3D→2D）：形状不同时展平，逐元素序由折叠契约保证
    （quantize.cpp choose_output_layout）；元素数不一致为结构硬断言。"""
    if q.shape != r.shape:
        assert q.numel() == r.numel(), f"{name}: 元素数不一致 {q.shape} vs {r.shape}"
        q, r = q.reshape(-1), r.reshape(-1)
    return q, r


def quantized_group_check(q: torch.Tensor, r: torch.Tensor, q_type: str) -> tuple[float, float, float, bool]:
    """量化组门槛 → (max|Δ|, amax, rel, ok)：rel = max|Δ| / max(amax, 1e-30)，amax 取自 fp16 参考；
    ok = rel ≤ REL_GATES[q_type]（闭区间）。"""
    diff = (q - r).abs()
    amax = float(r.abs().max())
    max_d = float(diff.max()) if diff.numel() else 0.0
    rel = max_d / max(amax, 1e-30)
    return max_d, amax, rel, rel <= REL_GATES[q_type]


def finalize_report(failures: list[str], report_only: bool) -> None:
    """有超差时默认抛 AssertionError；--report-only 只打印画像，不作为验收结论。"""
    if not failures:
        print("\n[L0] 全部门槛通过 ✔")
        return
    print(f"\n[L0] {len(failures)} 项超差:")
    for f in failures[:20]:
        print(f"[L0]   {f}")
    if not report_only:
        raise AssertionError(f"L0 块级校验失败：{len(failures)} 项超差（--report-only 可看全画像）")
    print("[L0] [report-only] 画像输出完毕（不作为验收结论）")


def check_tensors(quant: dict, ref: dict, verbose: bool = False) -> tuple[list[str], dict[str, list], int]:
    """逐张量校验（按名称排序）→ (超差列表, 每类型汇总 {类型: [计数, 最差 rel, 最差张量]}, 保留组数)。
    单个张量超差只记录并打印 FAIL，继续诊断其余张量；fp16 基准非 F16、元素数不一致为结构硬断言。"""
    failures: list[str] = []
    summary: dict[str, list] = {}
    n_preserved = 0
    for name in sorted(quant):
        q_data, q_type = quant[name]
        r_data, r_type = ref[name]
        assert r_type == "F16", f"fp16 基准出现非 F16 张量 {name}: {r_type}"

        if q_type not in REL_GATES:
            # 保留组：数据逐字节一致（preserved_bytes_identical）
            ok = preserved_bytes_identical(q_type, r_type, q_data, r_data)
            n_preserved += 1
            if not ok:
                failures.append(f"{name}: 保留组 {q_type} 与 fp16 输入非逐字节一致")
                print(f"[L0]   FAIL {name}: 保留组 {q_type} 数据与 fp16 输入不一致")
            continue

        q = dequant_fp32(q_data, q_type)
        r = dequant_fp32(r_data, r_type)
        q, r = align_folded_shapes(q, r, name)
        max_d, amax, rel, ok = quantized_group_check(q, r, q_type)
        gate = REL_GATES[q_type]

        q2 = q.reshape(-1, q.shape[-1]) if q.ndim > 1 else q.reshape(1, -1)
        r2 = r.reshape(-1, r.shape[-1]) if r.ndim > 1 else r.reshape(1, -1)
        cos_min, cos_mean, n_main, n_near0 = row_cos_stats(q2, r2)
        entry = summary.setdefault(q_type, [0, 0.0, ""])
        entry[0] += 1
        if rel > entry[1]:
            entry[1], entry[2] = rel, name

        flag = "OK" if ok else "FAIL"
        if verbose or not ok:
            print(f"[L0]   {flag} {name} ({q_type} {tuple(q_data.shape)}): "
                  f"max|Δ|={max_d:.3e} amax={amax:.3e} rel={rel:.3e} (≤{gate:.3e}) "
                  f"row_cos[主幅值 {n_main} 行] min={cos_min:.6f} mean={cos_mean:.6f} "
                  f"近零行 {n_near0}")
        if not ok:
            failures.append(f"{name}: {q_type} rel={rel:.3e} 超上界 {gate:.3e}")
    return failures, summary, n_preserved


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
    check_name_sets(quant, ref)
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

    quantized = any(t in full_stats for t in ("Q4_0", "Q8_0"))
    if quantized:
        expect_full, _ = expected_histograms(distill_extra, checked_f16_groups(reader))
        assert full_stats == expect_full, f"全文件类型直方图 {full_stats} ≠ 预期 {expect_full}"
    else:
        assert full_stats == {"F16": EXPECTED_TOTAL + distill_extra}, f"fp16 基线直方图异常: {full_stats}"
        print("[L0] 未检出量化张量，按 fp16 自对照口径运行（全部应逐字节一致）")

    # ---- 逐张量校验 ----
    failures, summary, n_preserved = check_tensors(quant, ref, verbose=args.verbose)

    # ---- 汇总 ----
    print(
        f"\n[L0] ========== 汇总（{len(quant)} 张量：量化 {len(quant) - n_preserved} "
        f"+ 保留 {n_preserved}） ==========")
    for type_name in sorted(summary):
        count, worst_rel, worst_name = summary[type_name]
        print(f"[L0]   {type_name}: {count} 张量, 最差 rel=max|Δ|/amax={worst_rel:.3e} "
              f"(上界 {REL_GATES[type_name]:.3e}) @ {worst_name}")
    print(f"[L0]   保留组（F16 逐字节一致）: {n_preserved} 张量")

    finalize_report(failures, args.report_only)


if __name__ == "__main__":
    main()
