#!/usr/bin/env python
"""生成 VoxCPM1.5 蒸馏版 583 张量的 C++ 静态清单（仅供 CTest，运行时无需读模型）。

预期类型与输出布局由本脚本按 README「在役量化策略」表用 Python **独立推算**
（不是 quantize.cpp 的翻译），再经人工复核；禁止用被测量化器的输出覆盖预期。
`--check-product` 只做交叉核对：读取在役产物逐张量类型/形状并与推算结果比对，
差异逐条打印，供人工查明原因后以策略表为准修改本脚本的规则。

用法（在 model-export 的 .venv 下，于 quantization/ 目录）:
    python tests/fixtures/gen_voxcpm15_manifest.py            # 写头文件
    python tests/fixtures/gen_voxcpm15_manifest.py --check-product \\
        ../models/voxcpm1.5-0.5b-cfg-k12_single_v1-q4_0.gguf    # 只核对
生成后运行 clang-format -i tests/fixtures/voxcpm15_distill_manifest.h。
"""
from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from pathlib import Path

from gguf import GGUFReader

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
MODELS = dict(
    map(str.strip, line.split("=", 1))
    for line in (ROOT / "config/model-defaults.env").read_text().splitlines()
    if line.strip() and not line.lstrip().startswith("#")
)
DEFAULT_FP16 = ROOT / "models" / MODELS["CFG_FP16"]
DEFAULT_OUT = HERE / "voxcpm15_distill_manifest.h"

QK = 32  # Q4_0 / Q8_0 块大小：折叠后行宽须整除

# ---- 策略表（README「在役量化策略」，自上而下优先） ----
TRANSPOSE_CONV_RE = re.compile(r"^audio_vae\.decoder\.model\.\d+\.block\.1\.weight$")
DIT_MLP_RE = re.compile(r"^dit\.decoder\.layers\.(\d+)\.mlp\.(gate|up|down)_proj\.weight$")
Q8_PREFIXES = (
    "fsq_layer.", "base_lm.", "residual_lm.", "feat_encoder.",
)
Q8_EXACT = {
    "lm_to_dit_proj.weight", "res_to_dit_proj.weight",
    "enc_to_lm_proj.weight",
}
PRESERVE_PREFIXES = ("stop_proj.", "stop_head.")
PRESERVE_EXACT = {"feat_encoder.special_token", "output_norm.weight"}


def n_dims_of(ne: list[int]) -> int:
    """与 ggml_n_dims 同义：最高一个 >1 的维度序号 + 1，全 1 为 1。"""
    for i in (3, 2, 1):
        if ne[i] > 1:
            return i + 1
    return 1


def is_matrix(ne: list[int]) -> bool:
    return ne[2] == 1 and ne[3] == 1


def expected_default(name: str, ne: list[int]) -> tuple[str, list[int]]:
    """默认策略（q4_0 基底，无 keep-f16）→ (类型, 输出 ne)。"""
    nd = n_dims_of(ne)
    base = "Q4_0"

    def folded() -> list[int]:
        return [ne[0] * ne[1], ne[2], 1, 1]

    def aligned(out_ne: list[int], typ: str) -> bool:
        return typ == "F16" or out_ne[0] % QK == 0

    # AudioVAE 子树优先于一切
    if name.startswith("audio_vae."):
        if name.endswith((".bias", ".alpha")):
            return "F16", ne
        if nd == 3 and ne[0] == 7 and ne[1] == 1:
            return "F16", ne  # depthwise 7×1×C
        if TRANSPOSE_CONV_RE.match(name):
            out = folded() if nd == 3 else ne
            return ("Q8_0", out) if aligned(out, "Q8_0") else ("F16", ne)
        if name.endswith(".weight"):
            out = folded() if nd == 3 else ne
            return (base, out) if aligned(out, base) else ("F16", ne)  # 普通卷积回退 F16
        return base, ne

    # 通用保留组
    if name.startswith(PRESERVE_PREFIXES) or name in PRESERVE_EXACT or nd < 2:
        return "F16", ne
    if name.endswith((".bias", ".alpha", "_norm.weight", ".output_norm.weight")):
        return "F16", ne

    # DiT 二维矩阵：SwiGLU MLP（层 ≥1）Q8_0，其余 F16
    if name.startswith("dit.") and is_matrix(ne):
        m = DIT_MLP_RE.match(name)
        if m and int(m.group(1)) != 0:
            return "Q8_0", ne
        return "F16", ne

    if name in Q8_EXACT or name.startswith(Q8_PREFIXES):
        return "Q8_0", ne

    out_ne = ne
    return (base, out_ne) if aligned(out_ne, base) else ("F16", ne)


TYPE_ENUM = {"Q4_0": "GGML_TYPE_Q4_0", "Q8_0": "GGML_TYPE_Q8_0", "F16": "GGML_TYPE_F16", "F32": "GGML_TYPE_F32",
             "I32": "GGML_TYPE_I32"}


def read_manifest(path: Path) -> list[tuple[str, str, list[int]]]:
    reader = GGUFReader(str(path))
    rows = []
    for t in reader.tensors:
        ne = [1, 1, 1, 1]
        for i, d in enumerate(t.shape):
            ne[i] = int(d)
        rows.append((t.name, t.tensor_type.name, ne))
    return rows


def derive(rows: list[tuple[str, str, list[int]]]) -> list[tuple[str, list[int], str, str, list[int]]]:
    out = []
    for name, in_type, ne in rows:
        typ, out_ne = expected_default(name, ne)
        out.append((name, ne, in_type, typ, out_ne))
    return out


def check_product(derived: list[tuple[str, list[int], str, str, list[int]]], product: Path) -> int:
    actual = {name: (typ, ne) for name, typ, ne in read_manifest(product)}
    bad = 0
    for name, _, _, typ, out_ne in derived:
        a = actual.get(name)
        if a is None:
            print(f"  产物缺少 {name}")
            bad += 1
            continue
        if a[0] != typ:
            print(f"  类型差异 {name}: 推算 {typ} / 产物 {a[0]}")
            bad += 1
        a_ne = list(a[1]) + [1] * (4 - len(a[1]))
        if a_ne[: n_dims_of(out_ne)] != out_ne[: n_dims_of(out_ne)]:
            print(f"  形状差异 {name}: 推算 {out_ne} / 产物 {a_ne}")
            bad += 1
    extra = sorted(set(actual) - {r[0] for r in derived})
    if extra:
        print(f"  产物多出 {len(extra)} 个张量: {extra[:5]}")
        bad += len(extra)
    return bad


def write_header(derived: list[tuple[str, list[int], str, str, list[int]]], source: Path, out: Path,
                 cross_check: str) -> None:
    lines = [
        "// VoxCPM1.5 蒸馏版 583 张量元信息清单（仅供 CTest，运行时无需读取模型）。",
        f"// 来源：{source.name}（VoxCPM1.5 蒸馏版，{len(derived)} 张量，全 F16 输入）。",
        "// 生成：tests/fixtures/gen_voxcpm15_manifest.py（model-export 的 .venv），",
        "//       预期类型与布局按 README「在役量化策略」表用 Python 独立推算并经人工复核。",
        f"// 交叉核对：{cross_check}",
        "// 禁止用被测量化器的输出覆盖本表；模型更新后重新生成并复核。",
        "#pragma once",
        "",
        '#include <cstddef>',
        '#include <cstdint>',
        "",
        '#include "ggml.h"',
        "",
        "namespace voxcpm {",
        "namespace testfixtures {",
        "",
        "struct ManifestEntry {",
        "    const char* name;",
        "    int64_t ne[4];                // 输入 ggml 维度",
        "    int n_dims;                   // 输入维度数",
        "    ggml_type input_type;",
        "    ggml_type expected_type;      // 默认策略（q4_0 基底，无 keep-f16）",
        "    int expected_n_dims;          // 折叠后的输出维度数",
        "    int64_t expected_ne[4];       // 折叠后的输出维度",
        "};",
        "",
        f"inline constexpr size_t kVoxcpm15DistillManifestCount = {len(derived)};",
        "// 数据表每张量一行，不交给 clang-format 重排（长条目会被拆成一列一个 token）。",
        "// clang-format off",
        "inline constexpr ManifestEntry kVoxcpm15DistillManifest[] = {",
    ]
    def braced(values: list[int]) -> str:
        return "{" + ", ".join(str(int(v)) for v in values) + "}"

    for name, ne, in_type, typ, out_ne in derived:
        lines.append(
            f'    {{"{name}", {braced(ne)}, {n_dims_of(ne)}, {TYPE_ENUM[in_type]}, {TYPE_ENUM[typ]}, '
            f'{n_dims_of(out_ne)}, {braced(out_ne)}}},'
        )
    lines += [
        "};",
        "// clang-format on",
        "",
        "}  // namespace testfixtures",
        "}  // namespace voxcpm",
        "",
    ]
    out.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fp16", type=Path, default=DEFAULT_FP16, help="同源 FP16 GGUF（只读元信息）")
    ap.add_argument("--output", type=Path, default=DEFAULT_OUT, help="输出的 C++ 头文件")
    ap.add_argument("--check-product", type=Path, default=None, help="在役产物 GGUF，只做交叉核对不写文件")
    ap.add_argument("--cross-check-note", default="尚未与在役产物交叉核对（运行 --check-product 后更新本行）。",
                    help="写入头文件的交叉核对记录")
    args = ap.parse_args()

    if not args.fp16.is_file():
        sys.exit(f"缺少 FP16 GGUF: {args.fp16}")

    rows = read_manifest(args.fp16)
    names = [r[0] for r in rows]
    if len(set(names)) != len(names):
        sys.exit("FP16 GGUF 张量名不唯一")
    derived = derive(rows)
    hist = Counter(typ for _, _, _, typ, _ in derived)
    folded = [n for n, ne, _, typ, out_ne in derived if n_dims_of(ne) != n_dims_of(out_ne) or ne != out_ne]
    print(f"[manifest] {len(derived)} 张量: {dict(sorted(hist.items()))}, 折叠 {len(folded)}")
    by_group: dict[str, Counter] = {}
    for name, _, _, typ, _ in derived:
        key = name.split(".")[0] if not name.startswith("audio_vae.") else "audio_vae." + name.split(".")[2]
        if name.startswith("dit.decoder.layers."):
            key = "dit.decoder.layers"
        by_group.setdefault(key, Counter())[typ] += 1
    for key in sorted(by_group):
        print(f"  {key:<32s} {dict(sorted(by_group[key].items()))}")

    if args.check_product is not None:
        bad = check_product(derived, args.check_product)
        print(f"[manifest] 交叉核对 {args.check_product.name}: {'一致' if bad == 0 else f'{bad} 处差异'}")
        sys.exit(1 if bad else 0)

    cross = args.cross_check_note
    write_header(derived, args.fp16, args.output, cross)
    print(f"[manifest] 已写入 {args.output}")


if __name__ == "__main__":
    main()
