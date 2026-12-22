"""字节对拍：本实现伪量化结果 vs gguf.quants vs 两份 ggml 参考 vs 现有 GGUF 文件中的张量。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from gguf import GGMLQuantizationType as QT
from gguf import quantize as gguf_quantize

from . import ggml_ref
from .fakequant import fp16_round, quantize_q4_0, quantize_q8_0, to_bytes

TARGET_TO_GGUF = {"f16": QT.F16, "q8_0": QT.Q8_0, "q4_0": QT.Q4_0}
GGUF_NAME_TO_TARGET = {"F16": "f16", "Q8_0": "q8_0", "Q4_0": "q4_0"}


def ours_bytes(w: torch.Tensor, target: str) -> bytes:
    """整张量按 ggml 行主序落盘布局序列化（F16 即 fp16_round 后的字节）。"""
    w = w.detach().cpu()
    if target == "f16":
        return fp16_round(w).to(torch.float16).numpy().tobytes()
    blocks = quantize_q8_0(w) if target == "q8_0" else quantize_q4_0(w)
    return to_bytes(blocks, target)


def gguf_bytes(w: torch.Tensor, target: str) -> bytes:
    """gguf.quants：输入先做 F16 舍入（与 record_distill_dit.py:63 同路）。F16 返回 float16 数组需 view。"""
    w16 = w.detach().cpu().to(torch.float16).float().numpy()
    q = gguf_quantize(w16, TARGET_TO_GGUF[target])
    return (q.view(np.uint8) if q.dtype == np.float16 else q).tobytes()


def ggml_bytes(w: torch.Tensor, target: str, lib: ggml_ref.GgmlRef) -> bytes | None:
    """两份 ggml 参考实现；Q4_0 对全 −0.0 块之外的输入均逐字节权威。F16 走 ggml_fp32_to_fp16_row。"""
    w16 = w.detach().cpu().to(torch.float16).float().numpy()
    if target == "f16":
        return lib.fp32_to_fp16(w16).view(np.uint8).tobytes()
    return lib.quantize(w16, target)


def tensor_parity(
    w: torch.Tensor, target: str, libs=(), gguf_files: dict[str, tuple[str, bytes]] | None = None
) -> dict:
    """单张量对拍结果。

    gguf_files 为 {文件名: (文件内类型名, 文件内字节)}；类型与布局不符时记 type_mismatch，不比对字节。
    """
    ours = ours_bytes(w, target)
    out = {"target": target, "n_bytes": len(ours), "ok_gguf_pkg": ours == gguf_bytes(w, target)}
    for lib in libs:
        ref = ggml_bytes(w, target, lib)
        out[f"ok_ggml_{lib.version}"] = ref is not None and ours == ref
    for name, (file_type, file_bytes) in (gguf_files or {}).items():
        out[f"file_type_{name}"] = file_type
        if GGUF_NAME_TO_TARGET.get(file_type) != target:
            out["type_mismatch"] = True
        else:
            out[f"ok_file_{name}"] = ours == file_bytes
    keys = [k for k in out if k.startswith("ok_")]
    out["ok"] = all(out[k] for k in keys)
    return out


def _raw_bytes(data: np.ndarray) -> bytes:
    """GGUFReader 对 F16 张量给 float16 数组（需 view 成字节），量化张量给 uint8。"""
    return data.view(np.uint8).tobytes() if data.dtype == np.float16 else np.ascontiguousarray(data).tobytes()


def load_gguf_dit(path: Path) -> dict[str, tuple[str, bytes]]:
    """读取 GGUF 中 dit.* 张量：{state_dict 键: (类型名, 落盘字节)}。F16 张量 data 为 float16，量化张量为 uint8。"""
    from gguf import GGUFReader

    out = {}
    for t in GGUFReader(str(path)).tensors:
        if not t.name.startswith("dit."):
            continue
        data = t.data
        out[t.name[4:]] = (t.tensor_type.name, _raw_bytes(data))
    return out


def summarize_parity(per_tensor: dict[str, dict]) -> dict:
    keys = sorted({k for v in per_tensor.values() for k in v if k.startswith("ok_")})
    return {
        "n_tensors": len(per_tensor),
        "all_ok": all(v["ok"] for v in per_tensor.values()),
        "type_mismatch": sum(1 for v in per_tensor.values() if v.get("type_mismatch")),
        **{k: all(k in v and v[k] for v in per_tensor.values()) for k in keys},
    }
